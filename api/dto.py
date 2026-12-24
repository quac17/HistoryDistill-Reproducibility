# -*- coding: utf-8 -*-
"""DTO request và response của API. Trường lạ bị từ chối."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from schema.catalogs import ENTITY_ID_PREFIX, ENTITY_ID_WIDTH, EntityType
from schema.extract import ExtractionResult

STRICT = ConfigDict(extra="forbid")


class ErrorResponse(BaseModel):
    model_config = STRICT
    code: str
    message: str


class ExtractRequest(BaseModel):
    model_config = STRICT
    text: str = Field(min_length=1)


class RoutingInfo(BaseModel):
    model_config = STRICT
    branch: Literal["fast_path", "arbiter", "hitl"]
    confidence: float
    hard_flags: list[str] = Field(default_factory=list)
    reason: str = ""


class ExtractResponse(ExtractionResult):
    routing: RoutingInfo
    verification_status: Literal["DRAFT", "VERIFIED", "FLAGGED"] = "DRAFT"


class ResolveRequest(BaseModel):
    model_config = STRICT
    alias_name: str = Field(min_length=1)
    entity_type: EntityType | None = None


class ResolveResponse(BaseModel):
    model_config = STRICT
    status: Literal["matched", "FLAGGED"]
    entity_id: str | None = None
    canonical_name: str | None = None


class IngestRequest(ExtractionResult):
    chunk_id: str = Field(default="chunk_api_0001", min_length=1)

    @model_validator(mode="after")
    def entity_ids_when_present(self) -> "IngestRequest":
        for entity in self.entities:
            if not entity.entity_id:
                continue
            prefix = ENTITY_ID_PREFIX[entity.entity_type.value]
            width = ENTITY_ID_WIDTH[entity.entity_type.value]
            if not entity.entity_id.startswith(prefix) or not entity.entity_id[len(prefix):].isdigit():
                raise ValueError("entity_id không đúng mẫu mã mờ của %s" % entity.entity_type.value)
            if len(entity.entity_id) != len(prefix) + width:
                raise ValueError("entity_id không đúng mẫu mã mờ của %s" % entity.entity_type.value)
        return self


class IngestResponse(BaseModel):
    model_config = STRICT
    entity_count: int
    relation_count: int
    entity_ids: dict[str, str] = Field(default_factory=dict)
    run_id: int | None = None


class EntityEdge(BaseModel):
    model_config = STRICT
    relation_type: str
    head_id: str
    tail_id: str
    quote: str | None = None


class EntityResponse(BaseModel):
    model_config = STRICT
    entity_id: str
    entity_type: str
    canonical_name: str
    verification_status: str
    edges: list[EntityEdge]


class PronounHit(BaseModel):
    model_config = STRICT
    surface: str
    kind: str
    start: int
    end: int
    antecedent: str | None = None
    status: Literal["resolved", "FLAGGED"]
    note: str = ""
    resolution_rule: str = ""


class ChunkItem(BaseModel):
    model_config = STRICT
    chunk_id: str
    chunk_index: int
    source_title: str
    text: str
    word_count: int
    role: str
    parent_chunk_id: str | None = None
    context_envelope: dict[str, Any] = Field(default_factory=dict)
    pronouns: list[PronounHit]


class ChunkRequest(BaseModel):
    model_config = STRICT
    text: str = Field(min_length=1)
    source_title: str = Field(min_length=1)


class ChunkResponse(BaseModel):
    model_config = STRICT
    chunks: list[ChunkItem]


class HealthResponse(BaseModel):
    model_config = STRICT
    postgres: bool
    neo4j: bool


class NormalizeRequest(BaseModel):
    model_config = STRICT
    text: str = Field(min_length=1)


class NormalizeResponse(BaseModel):
    model_config = STRICT
    text: str
    time_spans: list[dict]
    measurements: list[dict]



class Flow1IngestRequest(BaseModel):
    model_config = STRICT
    text: str = Field(min_length=1)
    source_title: str = "Untitled"
    citation: dict[str, Any] = Field(default_factory=dict)
    a_ref: float | None = None
    already_chunked: bool = False
    run_arbiter: bool = True
    use_db_verify: bool = True
    sync_kb_from_db: bool = True
    persist_db: bool = False


class Flow1IngestResponse(BaseModel):
    model_config = STRICT
    summary: dict[str, int]
    chunks: list[dict[str, Any]]


class Flow2QueryRequest(BaseModel):
    model_config = STRICT
    query: str = Field(min_length=1)
    mode: Literal["STUDENT_EXAM_PREP", "INQUIRY_LEARNING", "ACADEMIC_RESEARCH"] = "INQUIRY_LEARNING"
    entity_type: EntityType | None = None
    year_from: int | None = None
    year_to: int | None = None
    top_k_sources: int = Field(default=5, ge=1, le=20)
    max_passages_per_source: int = Field(default=2, ge=1, le=10)
    include_graph_facts: bool = True
    retrieval_strategy: Literal["hybrid", "bm25_only", "graph_only"] = "hybrid"


class Flow2QueryResponse(BaseModel):
    model_config = STRICT
    version: str
    mode: str
    retrieval_strategy: str
    status: Literal["RESOLVED", "AMBIGUOUS", "SUGGESTION_ONLY", "LEXICAL_FALLBACK", "NOT_FOUND"]
    query_analysis: dict[str, Any]
    matched_entities: list[dict[str, Any]] = Field(default_factory=list)
    did_you_mean: list[dict[str, Any]] = Field(default_factory=list)
    corroboration_flags: list[str] = Field(default_factory=list)
    graph_facts: list[dict[str, Any]] = Field(default_factory=list)
    top_sources: list[dict[str, Any]] = Field(default_factory=list)
    flat_top_passages: list[dict[str, Any]] = Field(default_factory=list)
    latency_ms: float


class Flow2EntitySourcesResponse(BaseModel):
    model_config = STRICT
    version: str
    mode: str
    entity: dict[str, Any]
    corroboration_flags: list[str] = Field(default_factory=list)
    graph_facts: list[dict[str, Any]] = Field(default_factory=list)
    top_sources: list[dict[str, Any]] = Field(default_factory=list)
    latency_ms: float

