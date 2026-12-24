# -*- coding: utf-8 -*-
"""Các route của đồ án."""
from __future__ import annotations

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from api.db import DatabaseDown, postgres, require_databases
from api.dto import (
    ChunkItem,
    ChunkRequest,
    ChunkResponse,
    EntityEdge,
    EntityResponse,
    ErrorResponse,
    ExtractRequest,
    ExtractResponse,
    Flow1IngestRequest,
    Flow1IngestResponse,
    Flow2EntitySourcesResponse,
    Flow2QueryRequest,
    Flow2QueryResponse,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    NormalizeRequest,
    NormalizeResponse,
    PronounHit,
    ResolveRequest,
    ResolveResponse,
)
from schema.catalogs import ENTITY_ID_PREFIX, ENTITY_ID_WIDTH
from services.chunk_service import chunk_document
from services.extract_service import ExtractNotReady, extract_5w1h, outcome_to_dict
from services.extract_validate import ExtractValidationError
from services.ingest_service import ingest_extraction
from services.llm_client import LlmError
from services.normalize_service import normalize_text
from services.resolve_service import resolve_alias

router = APIRouter()


def error(status: int, code: str, message: str) -> JSONResponse:
    body = ErrorResponse(code=code, message=message)
    return JSONResponse(status_code=status, content=body.model_dump())


def not_ready(exc: DatabaseDown) -> JSONResponse:
    return error(503, "database_down", exc.message)


@router.get("/health", response_model=HealthResponse)
def health():
    body = HealthResponse(postgres=False, neo4j=False)
    try:
        from api.db import neo4j_ok, postgres_ok

        body = HealthResponse(postgres=postgres_ok(), neo4j=neo4j_ok())
    except Exception as exc:  # noqa: BLE001
        return error(503, "database_down", str(exc))
    if not body.postgres or not body.neo4j:
        return error(503, "database_down", "PostgreSQL hoặc Neo4j chưa sẵn sàng.")
    return body


@router.post("/chunks", response_model=ChunkResponse)
def chunks(body: ChunkRequest) -> ChunkResponse:
    records = chunk_document(body.text, body.source_title)
    items = [
        ChunkItem(
            chunk_id=record["chunk_id"],
            chunk_index=record["chunk_index"],
            source_title=record["source_title"],
            text=record["text"],
            word_count=record["word_count"],
            role=record["role"],
            parent_chunk_id=record["parent_chunk_id"],
            pronouns=[PronounHit.model_validate(hit) for hit in record["pronouns"]],
        )
        for record in records
    ]
    return ChunkResponse(chunks=items)


def _json_safe(value):
    from decimal import Decimal

    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    return value


@router.post("/normalize", response_model=NormalizeResponse)
def normalize_route(body: NormalizeRequest) -> NormalizeResponse:
    result = normalize_text(body.text)
    return NormalizeResponse(
        text=result["text"],
        time_spans=_json_safe(result["time_spans"]),
        measurements=_json_safe(result["measurements"]),
    )


@router.post("/extract-5w1h", response_model=ExtractResponse)
def extract_5w1h_route(body: ExtractRequest):
    try:
        outcome = extract_5w1h(body.text)
    except ValueError as exc:
        return error(422, "schema", str(exc))
    except ExtractNotReady as exc:
        return error(501, "not_implemented", exc.message)
    except ExtractValidationError as exc:
        return error(422, "schema", exc.message)
    except LlmError as exc:
        return error(502, "llm_error", exc.message)
    return ExtractResponse.model_validate(outcome_to_dict(outcome))


@router.post("/resolve-entity", response_model=ResolveResponse)
def resolve_entity(body: ResolveRequest):
    try:
        require_databases()
        entity_type = body.entity_type.value if body.entity_type is not None else None
        result = resolve_alias(body.alias_name, entity_type)
    except DatabaseDown as exc:
        return not_ready(exc)
    except Exception as exc:  # noqa: BLE001
        return error(503, "database_down", str(exc))
    return ResolveResponse.model_validate(result)


def _valid_entity_id(entity_id: str) -> bool:
    for entity_type, prefix in ENTITY_ID_PREFIX.items():
        width = ENTITY_ID_WIDTH[entity_type]
        suffix = entity_id[len(prefix):]
        if entity_id.startswith(prefix) and suffix.isdigit() and len(suffix) == width:
            return True
    return False


@router.post("/ingest-graph", response_model=IngestResponse)
def ingest_graph(body: IngestRequest):
    try:
        require_databases()
        result = ingest_extraction(body, chunk_id=body.chunk_id)
    except DatabaseDown as exc:
        return not_ready(exc)
    except (ValueError, SystemExit) as exc:
        return error(422, "schema", str(exc))
    except Exception as exc:  # noqa: BLE001
        return error(503, "database_down", str(exc))
    return IngestResponse(
        entity_count=result["entity_count"],
        relation_count=result["relation_count"],
        entity_ids=result["entity_ids"],
        run_id=result.get("run_id"),
    )


@router.get("/entities/{entity_id}", response_model=EntityResponse)
def get_entity(entity_id: str):
    if not _valid_entity_id(entity_id):
        return error(422, "schema", "entity_id không đúng mẫu mã mờ")
    try:
        require_databases()
        with postgres() as conn:
            entity = conn.execute(
                """
                SELECT entity_id, entity_type, canonical_name, verification_status
                FROM dim_entities
                WHERE entity_id = %s
                """,
                (entity_id,),
            ).fetchone()
            if entity is None:
                return error(404, "not_found", "Không có chủ thể %s" % entity_id)
            edges = conn.execute(
                """
                SELECT relation_type, head_id, tail_id, quote
                FROM entity_relations
                WHERE head_id = %s OR tail_id = %s
                ORDER BY relation_id
                """,
                (entity_id, entity_id),
            ).fetchall()
    except DatabaseDown as exc:
        return not_ready(exc)
    except Exception as exc:  # noqa: BLE001
        return error(503, "database_down", str(exc))
    return EntityResponse(
        entity_id=entity["entity_id"],
        entity_type=entity["entity_type"],
        canonical_name=entity["canonical_name"],
        verification_status=entity["verification_status"],
        edges=[EntityEdge.model_validate(dict(edge)) for edge in edges],
    )



@router.post("/flow1/ingest", response_model=Flow1IngestResponse)
def flow1_ingest_route(body: Flow1IngestRequest):
    from services.arbiter_client import ArbiterError, ArbiterNotConfigured
    from services.flow1_ingestion import Flow1IngestionPipeline, load_project_env

    load_project_env()
    try:
        if body.persist_db:
            require_databases()
        pipeline = Flow1IngestionPipeline(use_db_prior=False, use_db_verify=body.use_db_verify)
        if body.sync_kb_from_db:
            try:
                pipeline.kb.sync_from_postgres(keep_static_seed=True)
            except Exception:
                if body.persist_db:
                    raise
        result = pipeline.ingest_document(
            body.text,
            source_title=body.source_title,
            citation=body.citation,
            a_ref=body.a_ref,
            already_chunked=body.already_chunked,
            run_arbiter=body.run_arbiter,
            persist_db=body.persist_db,
        )
    except DatabaseDown as exc:
        return not_ready(exc)
    except ArbiterNotConfigured as exc:
        return error(501, "arbiter_not_configured", exc.message)
    except ArbiterError as exc:
        return error(502, "arbiter_error", exc.message)
    except FileNotFoundError as exc:
        return error(503, "model_missing", str(exc))
    except Exception as exc:  # noqa: BLE001
        return error(500, "flow1_error", str(exc))
    return Flow1IngestResponse.model_validate(result)


_FLOW2_ENGINE_CACHE = None


def _get_flow2_engine():
    global _FLOW2_ENGINE_CACHE
    if _FLOW2_ENGINE_CACHE is None:
        from services.flow2_retrieval import Flow2RetrievalEngine, PortableKnowledgeStore, ROOT_DIR

        full_598 = ROOT_DIR / "data" / "eval" / "flow1_history" / "F1_ver3_full_598" / "flow1_full_F1_ver3_verified.jsonl"
        if full_598.exists():
            store = PortableKnowledgeStore.from_flow1_files(
                seed_jsonl=None,
                flow1_records_json=None,
                verified_jsonl=full_598,
            )
        else:
            store = PortableKnowledgeStore.from_flow1_files()
        _FLOW2_ENGINE_CACHE = Flow2RetrievalEngine(store)
    return _FLOW2_ENGINE_CACHE


@router.post("/flow2/query", response_model=Flow2QueryResponse)
def flow2_query_route(body: Flow2QueryRequest):
    try:
        engine = _get_flow2_engine()
        result = engine.query(
            body.query,
            mode=body.mode,
            entity_type=body.entity_type.value if body.entity_type is not None else None,
            year_from=body.year_from,
            year_to=body.year_to,
            top_k_sources=body.top_k_sources,
            max_passages_per_source=body.max_passages_per_source,
            include_graph_facts=body.include_graph_facts,
            retrieval_strategy=body.retrieval_strategy,
        )
    except Exception as exc:  # noqa: BLE001
        return error(500, "flow2_error", str(exc))
    return Flow2QueryResponse.model_validate(result)


@router.get("/flow2/entities/{entity_id}/sources", response_model=Flow2EntitySourcesResponse)
def flow2_entity_sources_route(
    entity_id: str,
    mode: str = "INQUIRY_LEARNING",
    top_k_sources: int = 8,
    max_passages_per_source: int = 2,
):
    try:
        engine = _get_flow2_engine()
        rec = engine.store.entities.get(entity_id)
        if rec is None:
            return error(404, "not_found", f"Không tìm thấy thực thể {entity_id} trong kho Luồng 2.")
        res = engine.query(
            rec.canonical_name,
            mode=mode,
            entity_type=rec.entity_type,
            top_k_sources=top_k_sources,
            max_passages_per_source=max_passages_per_source,
            include_graph_facts=True,
            retrieval_strategy="hybrid",
        )
    except Exception as exc:  # noqa: BLE001
        return error(500, "flow2_error", str(exc))
    return Flow2EntitySourcesResponse(
        version=res["version"],
        mode=res["mode"],
        entity={
            "entity_id": rec.entity_id,
            "entity_type": rec.entity_type,
            "canonical_name": rec.canonical_name,
            "aliases": rec.aliases[:10],
            "active_years": [rec.active_start_year, rec.active_end_year]
            if rec.active_start_year is not None
            else None,
            "chunk_count": len(rec.chunk_ids),
        },
        corroboration_flags=res["corroboration_flags"],
        graph_facts=res["graph_facts"],
        top_sources=res["top_sources"],
        latency_ms=res["latency_ms"],
    )

