# -*- coding: utf-8 -*-
"""Nạp DB G2: Stage 0 -> Resolve -> Rank-Protected Upsert -> Quarantine -> Transactional Outbox."""
from __future__ import annotations

import json
from decimal import Decimal
from enum import Enum
from typing import Any, Callable

from api.db import neo4j_driver, postgres
from schema.catalogs import NODE_PROPS, TYPE_TABLES, check_relation
from schema.extract import ExtractionResult
from services.resolve_service import (
    VERIFICATION_RANK,
    canonical_rank_for,
    consolidate_intra_doc,
    extract_event_year,
    is_ambiguous_surface,
    normalize_surface,
    resolve_mention_g2,
    strip_domain_prefix,
)

_NEO4J_DRIVER = None


def get_neo4j_driver():
    """Singleton Neo4j driver tránh đóng/mở pool lặp lại theo từng chunk."""
    global _NEO4J_DRIVER
    if _NEO4J_DRIVER is None:
        _NEO4J_DRIVER = neo4j_driver()
    return _NEO4J_DRIVER


def close_neo4j_driver() -> None:
    global _NEO4J_DRIVER
    if _NEO4J_DRIVER is not None:
        _NEO4J_DRIVER.close()
        _NEO4J_DRIVER = None


def _plain(value: Any) -> Any:
    if value is None:
        return None
    if hasattr(value, "value") and not isinstance(value, (str, int, float, Decimal, bool)):
        inner = value.value
        if isinstance(inner, Enum):
            return inner.value
        return inner
    if isinstance(value, Enum):
        return value.value
    return value


def _entity_rank(entity: Any) -> int:
    """Xác định canonical_rank (1..5) từ alias khớp với canonical_name hoặc mặc định."""
    cname = normalize_surface(str(_plain(entity.canonical_name) or ""))
    best = 5
    for alias in getattr(entity, "aliases", ()) or ():
        if normalize_surface(alias.alias_name) == cname:
            best = min(best, canonical_rank_for(alias.alias_type))
    if best == 5 and _plain(entity.verification_status) == "VERIFIED":
        return 1
    return best


def _entity_row(entity: Any, *, context_year: int | None = None) -> dict[str, Any]:
    entity_type = _plain(entity.entity_type)
    active_start = _plain(getattr(entity, "birth_year", None)) or _plain(
        getattr(entity, "solar_year_start", None)
    )
    active_end = _plain(getattr(entity, "death_year", None)) or _plain(
        getattr(entity, "solar_year_end", None)
    )
    if entity_type == "Event" and active_start is None:
        active_start = extract_event_year(entity, context_year)
        active_end = active_start

    row = {
        "entity_id": entity.entity_id,
        "entity_type": entity_type,
        "canonical_name": _plain(entity.canonical_name),
        "canonical_rank": _entity_rank(entity),
        "active_start_year": active_start,
        "active_end_year": active_end,
        "wikidata_id": entity.wikidata_id,
        "verification_status": _plain(entity.verification_status),
        "confidence_score": entity.confidence_score,
    }
    table, type_fields = TYPE_TABLES[row["entity_type"]]
    del table
    for name in type_fields:
        row[name] = _plain(getattr(entity, name, None))
    return row


def _mint_id(cur, entity_type: str) -> str:
    cur.execute("SELECT next_entity_id(%s)", (entity_type,))
    return cur.fetchone()["next_entity_id"]


def _upsert_entity_g2(cur, row: dict[str, Any]) -> None:
    """Rank-Protected Monotonic Upsert: không hạ cấp VERIFIED, không đè tên chuẩn."""
    entity_type = row["entity_type"]
    table, type_fields = TYPE_TABLES[entity_type]
    cur.execute(
        """
        INSERT INTO dim_entities (
            entity_id, entity_type, canonical_name, canonical_rank,
            active_start_year, active_end_year, wikidata_id,
            verification_status, confidence_score
        ) VALUES (
            %(entity_id)s, %(entity_type)s, %(canonical_name)s, %(canonical_rank)s,
            %(active_start_year)s, %(active_end_year)s, %(wikidata_id)s,
            %(verification_status)s, %(confidence_score)s
        )
        ON CONFLICT (entity_id) DO UPDATE SET
            canonical_name = CASE
                WHEN NOT dim_entities.is_locked_by_admin
                     AND EXCLUDED.canonical_rank < dim_entities.canonical_rank
                THEN EXCLUDED.canonical_name
                ELSE dim_entities.canonical_name
            END,
            canonical_rank = CASE
                WHEN NOT dim_entities.is_locked_by_admin
                THEN LEAST(dim_entities.canonical_rank, EXCLUDED.canonical_rank)
                ELSE dim_entities.canonical_rank
            END,
            active_start_year = COALESCE(dim_entities.active_start_year, EXCLUDED.active_start_year),
            active_end_year = COALESCE(dim_entities.active_end_year, EXCLUDED.active_end_year),
            wikidata_id = COALESCE(dim_entities.wikidata_id, EXCLUDED.wikidata_id),
            verification_status = CASE
                WHEN (CASE EXCLUDED.verification_status WHEN 'VERIFIED' THEN 3 WHEN 'DRAFT' THEN 2 ELSE 1 END)
                   > (CASE dim_entities.verification_status WHEN 'VERIFIED' THEN 3 WHEN 'DRAFT' THEN 2 ELSE 1 END)
                THEN EXCLUDED.verification_status
                ELSE dim_entities.verification_status
            END,
            confidence_score = COALESCE(
                GREATEST(dim_entities.confidence_score, EXCLUDED.confidence_score),
                dim_entities.confidence_score,
                EXCLUDED.confidence_score
            ),
            last_updated = now()
        """,
        row,
    )
    fields = ("entity_id", *type_fields)
    assignments = ", ".join(
        "%s = COALESCE(%s.%s, EXCLUDED.%s)" % (name, table, name, name)
        for name in fields
        if name != "entity_id"
    )
    cur.execute(
        "INSERT INTO %s (%s) VALUES (%s) ON CONFLICT (entity_id) DO UPDATE SET %s"
        % (
            table,
            ", ".join(fields),
            ", ".join("%%(%s)s" % name for name in fields),
            assignments or "entity_id = EXCLUDED.entity_id",
        ),
        {name: row.get(name) for name in fields},
    )


def _json_ready(obj: Any) -> Any:
    if isinstance(obj, Decimal):
        return float(obj)
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, dict):
        return {k: _json_ready(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_ready(v) for v in obj]
    return obj


def _relation_types_for_local(result: ExtractionResult, local_id: str) -> set[str]:
    return {
        rel.relation_type.value
        for rel in result.relations
        if rel.head_local_id == local_id or rel.tail_local_id == local_id
    }


def ingest_extraction(
    result: ExtractionResult,
    *,
    chunk_id: str = "chunk_api_0001",
    before_commit: Callable[[Any, dict[str, str]], None] | None = None,
    standoff_mentions: list[dict[str, Any]] | None = None,
    context_year: int | None = None,
    context_text: str | None = None,
    auto_resolve: bool = True,
    flush_neo4j: bool = True,
) -> dict[str, Any]:
    """G2: Stage 0 -> Resolve -> Rank-Protected Upsert -> Quarantine -> Transactional Outbox."""
    consolidated, _ = consolidate_intra_doc(result, standoff_mentions=standoff_mentions)

    local_to_id: dict[str, str] = {}
    flagged_locals: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    alias_rows: list[dict[str, Any]] = []
    outbox_relations: list[dict[str, Any]] = []
    outbox_id: int | None = None

    with postgres() as conn:
        with conn.cursor() as cur:
            # 1. Phân giải các thực thể chưa có mã mờ (hoặc giữ nguyên mã mờ nếu đã chỉ định)
            for entity in consolidated.entities:
                entity_type = _plain(entity.entity_type)
                entity_id = entity.entity_id
                if not entity_id and auto_resolve:
                    rel_types = _relation_types_for_local(consolidated, entity.local_id)
                    resolved_ids = set(local_to_id.values())
                    decision = resolve_mention_g2(
                        cur,
                        entity,
                        context_year=context_year,
                        relation_types=rel_types,
                        chunk_neighbors=resolved_ids,
                        mention_context=context_text,
                    )
                    if decision["decision"] == "MATCHED":
                        entity_id = decision["entity_id"]
                    elif decision["decision"] == "FLAGGED":
                        flagged_locals[entity.local_id] = {
                            "entity": entity,
                            "decision": decision,
                            "pending_relations": [],
                        }
                        continue

                if not entity_id:
                    entity_id = _mint_id(cur, entity_type)

                local_to_id[entity.local_id] = entity_id
                row = _entity_row(entity, context_year=context_year)
                row["entity_id"] = entity_id
                rows.append(row)
                _upsert_entity_g2(cur, row)

                # Ghi canonical_name và mọi alias vào entity_aliases kèm norm_alias
                all_aliases: list[tuple[str, str]] = [
                    (str(row["canonical_name"]), "CANONICAL")
                ]
                for alias in entity.aliases:
                    all_aliases.append((alias.alias_name, alias.alias_type))

                seen_names: set[str] = set()
                for alias_name, alias_type in all_aliases:
                    if alias_name in seen_names:
                        continue
                    seen_names.add(alias_name)
                    norm_core = strip_domain_prefix(
                        normalize_surface(alias_name), entity_type
                    )
                    alias_payload = {
                        "entity_id": entity_id,
                        "alias_name": alias_name,
                        "norm_alias": norm_core or normalize_surface(alias_name),
                        "alias_type": alias_type,
                        "is_ambiguous": is_ambiguous_surface(alias_name),
                        "source_citation": chunk_id,
                        "source_chunk_id": chunk_id,
                    }
                    alias_rows.append(alias_payload)
                    cur.execute(
                        """
                        INSERT INTO entity_aliases (
                            entity_id, alias_name, norm_alias, alias_type,
                            is_ambiguous, source_citation, source_chunk_id
                        ) VALUES (
                            %(entity_id)s, %(alias_name)s, %(norm_alias)s, %(alias_type)s,
                            %(is_ambiguous)s, %(source_citation)s, %(source_chunk_id)s
                        )
                        ON CONFLICT (entity_id, alias_name) DO UPDATE SET
                            norm_alias = COALESCE(entity_aliases.norm_alias, EXCLUDED.norm_alias),
                            source_citation = COALESCE(entity_aliases.source_citation, EXCLUDED.source_citation),
                            source_chunk_id = COALESCE(entity_aliases.source_chunk_id, EXCLUDED.source_chunk_id)
                        """,
                        alias_payload,
                    )

                for measurement in entity.measurements:
                    payload = {
                        "entity_id": entity_id,
                        "raw_expression": measurement.raw_expression,
                        "quantity_raw": measurement.quantity_raw,
                        "unit_raw": measurement.unit_raw,
                        "target_type": measurement.target_type,
                        "normalized_value_si": measurement.normalized_value_si,
                        "si_unit": measurement.si_unit,
                        "conversion_note": measurement.conversion_note,
                    }
                    cur.execute(
                        """
                        DELETE FROM entity_measurements
                        WHERE entity_id = %(entity_id)s AND raw_expression = %(raw_expression)s
                        """,
                        payload,
                    )
                    cur.execute(
                        """
                        INSERT INTO entity_measurements (
                            entity_id, raw_expression, quantity_raw, unit_raw, target_type,
                            normalized_value_si, si_unit, conversion_note
                        ) VALUES (
                            %(entity_id)s, %(raw_expression)s, %(quantity_raw)s, %(unit_raw)s,
                            %(target_type)s, %(normalized_value_si)s, %(si_unit)s, %(conversion_note)s
                        )
                        """,
                        payload,
                    )

            # 2. Nạp quan hệ (cách ly các cạnh có đầu mút FLAGGED sang unresolved_mentions)
            entity_types = {row["entity_id"]: row["entity_type"] for row in rows}
            relation_count = 0
            for relation in consolidated.relations:
                h_lid = relation.head_local_id
                t_lid = relation.tail_local_id
                if h_lid in flagged_locals or t_lid in flagged_locals:
                    rel_snapshot = {
                        "relation_type": relation.relation_type.value,
                        "head_local_id": h_lid,
                        "tail_local_id": t_lid,
                        "head_entity_id": local_to_id.get(h_lid),
                        "tail_entity_id": local_to_id.get(t_lid),
                        "quote": relation.quote,
                        "role": _plain(relation.role),
                        "place_role": _plain(relation.place_role),
                        "title": relation.title,
                        "official_rank": relation.official_rank,
                    }
                    if h_lid in flagged_locals:
                        flagged_locals[h_lid]["pending_relations"].append(rel_snapshot)
                    if t_lid in flagged_locals and t_lid != h_lid:
                        flagged_locals[t_lid]["pending_relations"].append(rel_snapshot)
                    continue

                head_id = local_to_id[h_lid]
                tail_id = local_to_id[t_lid]
                role_val = _plain(relation.role)
                place_role_val = _plain(relation.place_role)
                check_relation(
                    relation.relation_type.value,
                    entity_types[head_id],
                    entity_types[tail_id],
                    role_val,
                    place_role_val,
                )
                cur.execute(
                    """
                    INSERT INTO entity_relations (
                        head_id, relation_type, tail_id, source_chunk_ids, evidence_count, quote,
                        role, place_role, title, official_rank
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (
                        head_id, relation_type, tail_id,
                        COALESCE(role, ''), COALESCE(place_role, '')
                    ) DO UPDATE SET
                        source_chunk_ids = (
                            SELECT COALESCE(ARRAY_AGG(DISTINCT x), '{}')
                            FROM unnest(
                                COALESCE(entity_relations.source_chunk_ids, '{}')
                                || EXCLUDED.source_chunk_ids
                            ) AS x
                        ),
                        evidence_count = (
                            SELECT cardinality(COALESCE(ARRAY_AGG(DISTINCT x), '{}'))
                            FROM unnest(
                                COALESCE(entity_relations.source_chunk_ids, '{}')
                                || EXCLUDED.source_chunk_ids
                            ) AS x
                        ),
                        quote = COALESCE(entity_relations.quote, EXCLUDED.quote),
                        title = COALESCE(entity_relations.title, EXCLUDED.title),
                        official_rank = COALESCE(entity_relations.official_rank, EXCLUDED.official_rank)
                    """,
                    (
                        head_id,
                        relation.relation_type.value,
                        tail_id,
                        [chunk_id],
                        1,
                        relation.quote,
                        role_val,
                        place_role_val,
                        relation.title,
                        relation.official_rank,
                    ),
                )
                outbox_relations.append({
                    "head_id": head_id,
                    "tail_id": tail_id,
                    "relation_type": relation.relation_type.value,
                    "role_key": "%s|%s" % (role_val or "", place_role_val or ""),
                    "role": role_val,
                    "place_role": place_role_val,
                    "title": relation.title,
                    "official_rank": relation.official_rank,
                    "quote": relation.quote,
                    "chunks": [chunk_id],
                })
                relation_count += 1

            if before_commit is not None:
                before_commit(cur, local_to_id)

            # 3. Ghi hàng đợi cách ly unresolved_mentions (sau before_commit để doc_id đã tồn tại nếu có)
            for lid, info in flagged_locals.items():
                ent = info["entity"]
                surf = str(_plain(ent.canonical_name) or "")
                cur.execute(
                    """
                    INSERT INTO unresolved_mentions (
                        doc_id, local_id, surface_text, norm_surface, entity_type,
                        context_year, candidate_scores, pending_relations, entity_payload,
                        resolution_status
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, 'FLAGGED')
                    """,
                    (
                        chunk_id if chunk_id != "chunk_api_0001" else None,
                        lid,
                        surf,
                        normalize_surface(surf),
                        _plain(ent.entity_type),
                        context_year,
                        json.dumps(_json_ready(info["decision"].get("candidates", [])), ensure_ascii=False),
                        json.dumps(_json_ready(info["pending_relations"]), ensure_ascii=False),
                        json.dumps(_json_ready(ent.model_dump(mode="json")), ensure_ascii=False),
                    ),
                )

            # 4. Ghi Transactional Outbox trong CÙNG giao dịch PostgreSQL
            if rows or outbox_relations:
                aliases_by_id: dict[str, list[str]] = {}
                for al in alias_rows:
                    aliases_by_id.setdefault(al["entity_id"], []).append(al["alias_name"])
                outbox_nodes = []
                for r in rows:
                    props = {name: r[name] for name in NODE_PROPS if r.get(name) is not None}
                    props["aliases"] = list(dict.fromkeys(aliases_by_id.get(r["entity_id"], [])))
                    outbox_nodes.append({
                        "entity_id": r["entity_id"],
                        "entity_type": r["entity_type"],
                        "canonical_rank": r["canonical_rank"],
                        "props": _json_ready(props),
                    })
                cur.execute(
                    """
                    INSERT INTO graph_sync_outbox (aggregate_kind, aggregate_key, payload, sync_status)
                    VALUES ('INGEST_BATCH', %s, %s, 'PENDING')
                    RETURNING outbox_id
                    """,
                    (
                        chunk_id,
                        json.dumps(
                            {"chunk_id": chunk_id, "nodes": outbox_nodes, "relations": outbox_relations},
                            ensure_ascii=False,
                        ),
                    ),
                )
                outbox_row = cur.fetchone()
                outbox_id = outbox_row["outbox_id"] if outbox_row else None

        conn.commit()

    if flush_neo4j and outbox_id is not None:
        flush_outbox(outbox_id=outbox_id)

    return {
        "entity_count": len(rows),
        "relation_count": relation_count,
        "flagged_count": len(flagged_locals),
        "entity_ids": local_to_id,
        "run_id": None,
        "outbox_id": outbox_id,
    }


def apply_ingest_payload_neo4j(session, payload: dict[str, Any]) -> None:
    """Thực thi Batch Cypher UNWIND bất biến: hợp nhất tập aliases, không ghi đè."""
    nodes_by_label: dict[str, list[dict[str, Any]]] = {}
    for node in payload.get("nodes", []):
        nodes_by_label.setdefault(node["entity_type"], []).append(node)

    for label, batch in nodes_by_label.items():
        session.run(
            """
            UNWIND $batch AS item
            MERGE (n:%s {id: item.entity_id})
            ON CREATE SET n += item.props
            ON MATCH SET
                n.aliases = coalesce(n.aliases, []) + [
                    a IN coalesce(item.props.aliases, [])
                    WHERE NOT a IN coalesce(n.aliases, [])
                ],
                n.verification_status = CASE
                    WHEN coalesce(item.props.verification_status, 'DRAFT') = 'VERIFIED'
                         OR coalesce(n.verification_status, 'DRAFT') = 'VERIFIED'
                    THEN 'VERIFIED'
                    ELSE coalesce(n.verification_status, item.props.verification_status)
                END,
                n.wikidata_id = coalesce(n.wikidata_id, item.props.wikidata_id)
            """ % label,
            batch=batch,
        )

    rels_by_type: dict[str, list[dict[str, Any]]] = {}
    for rel in payload.get("relations", []):
        rels_by_type.setdefault(rel["relation_type"], []).append(rel)

    for rel_type, batch in rels_by_type.items():
        session.run(
            """
            UNWIND $batch AS rel
            MATCH (a {id: rel.head_id}), (b {id: rel.tail_id})
            MERGE (a)-[r:%s {role_key: rel.role_key}]->(b)
            WITH r, rel, [c IN rel.chunks WHERE NOT c IN coalesce(r.source_chunk_ids, [])] AS extra
            SET r.source_chunk_ids = coalesce(r.source_chunk_ids, []) + extra,
                r.evidence_count = size(coalesce(r.source_chunk_ids, []) + extra),
                r.quote = coalesce(r.quote, rel.quote),
                r.role = coalesce(r.role, rel.role),
                r.place_role = coalesce(r.place_role, rel.place_role),
                r.title = coalesce(r.title, rel.title),
                r.official_rank = coalesce(r.official_rank, rel.official_rank)
            """ % rel_type,
            batch=batch,
        )


def flush_outbox(*, outbox_id: int | None = None, limit: int = 100) -> dict[str, int]:
    """Đẩy các bản ghi PENDING/FAILED trong graph_sync_outbox sang Neo4j bằng Batch UNWIND."""
    with postgres() as conn:
        if outbox_id is not None:
            rows = conn.execute(
                """
                SELECT outbox_id, aggregate_kind, payload
                FROM graph_sync_outbox
                WHERE outbox_id = %s AND sync_status IN ('PENDING', 'FAILED')
                """,
                (outbox_id,),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT outbox_id, aggregate_kind, payload
                FROM graph_sync_outbox
                WHERE sync_status IN ('PENDING', 'FAILED')
                ORDER BY outbox_id ASC
                LIMIT %s
                """,
                (limit,),
            ).fetchall()

    if not rows:
        return {"synced": 0, "failed": 0}

    driver = get_neo4j_driver()
    synced = 0
    failed = 0
    with driver.session() as session:
        for row in rows:
            oid = row["outbox_id"]
            kind = row["aggregate_kind"]
            payload = row["payload"]
            if isinstance(payload, str):
                payload = json.loads(payload)
            try:
                if kind in ("INGEST_BATCH", "PROMOTE_MENTION"):
                    apply_ingest_payload_neo4j(session, payload)
                elif kind == "MERGE_ENTITY":
                    from services.merge_service import apply_merge_neo4j

                    apply_merge_neo4j(session, payload)
                elif kind == "UNMERGE_ENTITY":
                    from services.merge_service import apply_unmerge_neo4j

                    apply_unmerge_neo4j(session, payload)

                with postgres() as conn:
                    conn.execute(
                        """
                        UPDATE graph_sync_outbox
                        SET sync_status = 'SYNCED', synced_at = now(), last_error = NULL
                        WHERE outbox_id = %s
                        """,
                        (oid,),
                    )
                    conn.commit()
                synced += 1
            except Exception as exc:  # noqa: BLE001
                with postgres() as conn:
                    conn.execute(
                        """
                        UPDATE graph_sync_outbox
                        SET sync_status = 'FAILED',
                            retry_count = retry_count + 1,
                            last_error = %s
                        WHERE outbox_id = %s
                        """,
                        (str(exc)[:1000], oid),
                    )
                    conn.commit()
                failed += 1
    return {"synced": synced, "failed": failed}
