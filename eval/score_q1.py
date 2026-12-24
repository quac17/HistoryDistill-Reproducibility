# -*- coding: utf-8 -*-
"""Chấm Quy trình 1: NER strict/relaxed, RE, schema, hallucination."""
from __future__ import annotations

from collections import defaultdict
from typing import Any

from pydantic import ValidationError

from eval.gold_models import ExtractGoldCase, KPI_TARGETS
from schema.catalogs import EntityType, RelationType
from schema.extract import ExtractionResult, parse_extraction

SYMMETRIC = {"ALLIED_WITH", "RIVAL_OF"}


def _f1(precision: float, recall: float) -> float:
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": _f1(precision, recall),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "support": tp + fn,
    }


def _iou(a_start: int, a_end: int, b_start: int, b_end: int) -> float:
    inter = max(0, min(a_end, b_end) - max(a_start, b_start))
    union = max(a_end, b_end) - min(a_start, b_start)
    if union <= 0:
        return 0.0
    return inter / union


def _norm_name(name: str) -> str:
    return " ".join(name.strip().lower().split())


def _pred_span(entity) -> tuple[int, int, str]:
    cited = entity.canonical_name
    return cited.start, cited.end, _norm_name(cited.value)


def _match_entities(
    gold: ExtractGoldCase,
    prediction: ExtractionResult,
    *,
    relaxed: bool,
) -> tuple[int, int, int, dict[str, dict[str, int]], list[dict]]:
    gold_items = [
        {
            "type": item.entity_type.value,
            "start": item.start,
            "end": item.end,
            "name": _norm_name(item.canonical_name),
            "local_id": item.local_id or "%s:%s:%s" % (item.entity_type.value, item.start, item.end),
        }
        for item in gold.entities
    ]
    pred_items = []
    for entity in prediction.entities:
        start, end, name = _pred_span(entity)
        pred_items.append({
            "type": entity.entity_type.value,
            "start": start,
            "end": end,
            "name": name,
            "local_id": entity.local_id,
        })

    used_pred: set[int] = set()
    tp = 0
    per_type = {t.value: {"tp": 0, "fp": 0, "fn": 0} for t in EntityType}
    details = []

    for g in gold_items:
        found = None
        for index, p in enumerate(pred_items):
            if index in used_pred or p["type"] != g["type"]:
                continue
            if relaxed:
                ok = _iou(g["start"], g["end"], p["start"], p["end"]) >= 0.7
            else:
                ok = g["start"] == p["start"] and g["end"] == p["end"]
            if ok:
                found = index
                break
        if found is None:
            per_type[g["type"]]["fn"] += 1
            details.append({"kind": "fn", "gold": g})
        else:
            used_pred.add(found)
            tp += 1
            per_type[g["type"]]["tp"] += 1
            details.append({"kind": "tp", "gold": g, "pred": pred_items[found]})

    fp = 0
    for index, p in enumerate(pred_items):
        if index in used_pred:
            continue
        fp += 1
        per_type[p["type"]]["fp"] += 1
        details.append({"kind": "fp", "pred": p})

    fn = len(gold_items) - tp
    return tp, fp, fn, per_type, details


def _local_map(gold: ExtractGoldCase) -> dict[str, dict]:
    mapping = {}
    for item in gold.entities:
        local_id = item.local_id or "%s:%s:%s" % (item.entity_type.value, item.start, item.end)
        mapping[local_id] = {
            "type": item.entity_type.value,
            "start": item.start,
            "end": item.end,
            "name": _norm_name(item.canonical_name),
        }
    return mapping


def _pred_entity_key(entity) -> dict:
    start, end, name = _pred_span(entity)
    return {
        "type": entity.entity_type.value,
        "start": start,
        "end": end,
        "name": name,
        "local_id": entity.local_id,
    }


def _entity_equivalent(gold_e: dict, pred_e: dict, *, relaxed: bool) -> bool:
    if gold_e["type"] != pred_e["type"]:
        return False
    if relaxed:
        return _iou(gold_e["start"], gold_e["end"], pred_e["start"], pred_e["end"]) >= 0.7
    return gold_e["start"] == pred_e["start"] and gold_e["end"] == pred_e["end"]


def _score_relations(
    gold: ExtractGoldCase,
    prediction: ExtractionResult,
) -> dict[str, Any]:
    gold_map = _local_map(gold)
    pred_by_local = {entity.local_id: _pred_entity_key(entity) for entity in prediction.entities}

    gold_triples = []
    for relation in gold.relations:
        head = gold_map.get(relation.head_local_id)
        tail = gold_map.get(relation.tail_local_id)
        if head is None or tail is None:
            continue
        gold_triples.append({
            "head": head,
            "tail": tail,
            "type": relation.relation_type.value,
            "quote_ok": relation.end - relation.start == len(relation.quote),
            "role": relation.role,
            "place_role": relation.place_role,
            "title": relation.title,
            "symmetric": relation.relation_type.value in SYMMETRIC,
        })

    pred_triples = []
    for relation in prediction.relations:
        head = pred_by_local.get(relation.head_local_id)
        tail = pred_by_local.get(relation.tail_local_id)
        if head is None or tail is None:
            continue
        quote_ok = relation.end - relation.start == len(relation.quote)
        pred_triples.append({
            "head": head,
            "tail": tail,
            "type": relation.relation_type.value,
            "quote_ok": quote_ok,
            "role": relation.role.value if relation.role is not None else None,
            "place_role": relation.place_role.value if relation.place_role is not None else None,
            "title": relation.title,
            "symmetric": relation.relation_type.value in SYMMETRIC,
        })

    used: set[int] = set()
    tp = 0
    direction_ok = 0
    direction_total = 0
    attr_ok = 0
    attr_total = 0
    per_type = {t.value: {"tp": 0, "fp": 0, "fn": 0} for t in RelationType}
    confusion: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for g in gold_triples:
        found = None
        for index, p in enumerate(pred_triples):
            if index in used:
                continue
            if not p["quote_ok"]:
                continue
            same = (
                p["type"] == g["type"]
                and _entity_equivalent(g["head"], p["head"], relaxed=False)
                and _entity_equivalent(g["tail"], p["tail"], relaxed=False)
            )
            flipped = (
                g["symmetric"]
                and p["type"] == g["type"]
                and _entity_equivalent(g["head"], p["tail"], relaxed=False)
                and _entity_equivalent(g["tail"], p["head"], relaxed=False)
            )
            if same or flipped:
                found = index
                break
        if found is None:
            per_type[g["type"]]["fn"] += 1
            continue
        used.add(found)
        p = pred_triples[found]
        tp += 1
        per_type[g["type"]]["tp"] += 1
        confusion[g["type"]][p["type"]] += 1
        if not g["symmetric"]:
            direction_total += 1
            if _entity_equivalent(g["head"], p["head"], relaxed=False) and _entity_equivalent(
                g["tail"], p["tail"], relaxed=False
            ):
                direction_ok += 1
        attrs = ("role", "place_role", "title")
        if any(g[name] is not None for name in attrs):
            attr_total += 1
            if all(g[name] == p[name] for name in attrs):
                attr_ok += 1

    fp = 0
    for index, p in enumerate(pred_triples):
        if index in used:
            continue
        fp += 1
        per_type[p["type"]]["fp"] += 1
        confusion["__none__"][p["type"]] += 1

    fn = len(gold_triples) - tp
    micro = _prf(tp, fp, fn)
    class_scores = {}
    f1s = []
    for name, counts in per_type.items():
        score = _prf(counts["tp"], counts["fp"], counts["fn"])
        if counts["tp"] + counts["fp"] + counts["fn"] == 0:
            continue
        class_scores[name] = score
        f1s.append(score["f1"])
    macro_f1 = sum(f1s) / len(f1s) if f1s else 0.0
    return {
        "micro": micro,
        "macro_f1": macro_f1,
        "per_relation": class_scores,
        "directionality_accuracy": (direction_ok / direction_total) if direction_total else 1.0,
        "edge_attribute_accuracy": (attr_ok / attr_total) if attr_total else None,
        "confusion": {head: dict(tail) for head, tail in confusion.items()},
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def score_extract_case(
    gold: ExtractGoldCase,
    prediction: ExtractionResult | None = None,
    prediction_raw: dict | None = None,
    latency_ms: float | None = None,
) -> dict[str, Any]:
    schema_ok = False
    parsed = prediction
    if parsed is None and prediction_raw is not None:
        try:
            parsed = parse_extraction(prediction_raw)
            schema_ok = True
        except ValidationError:
            parsed = None
            schema_ok = False
    elif parsed is not None:
        schema_ok = True

    if parsed is None:
        return {
            "case_id": gold.case_id,
            "schema_ok": False,
            "schema_conformance_rate": 0.0,
            "ner_strict": _prf(0, 0, len(gold.entities)),
            "ner_relaxed": _prf(0, 0, len(gold.entities)),
            "relation": {
                "micro": _prf(0, 0, len(gold.relations)),
                "macro_f1": 0.0,
                "directionality_accuracy": 0.0,
            },
            "hallucination_rate": 1.0 if prediction_raw else 0.0,
            "latency_ms": latency_ms,
            "kpi_targets": KPI_TARGETS,
        }

    strict_tp, strict_fp, strict_fn, strict_per, _ = _match_entities(gold, parsed, relaxed=False)
    relax_tp, relax_fp, relax_fn, relax_per, _ = _match_entities(gold, parsed, relaxed=True)
    relation = _score_relations(gold, parsed)

    pred_count = len(parsed.entities) + len(parsed.relations)
    fp_entities = strict_fp
    fp_relations = relation["fp"]
    hallucination = (fp_entities + fp_relations) / pred_count if pred_count else 0.0

    def per_class(counts: dict[str, dict[str, int]]) -> dict[str, dict[str, float]]:
        out = {}
        for name, c in counts.items():
            if c["tp"] + c["fp"] + c["fn"] == 0:
                continue
            out[name] = _prf(c["tp"], c["fp"], c["fn"])
        return out

    return {
        "case_id": gold.case_id,
        "schema_ok": schema_ok,
        "schema_conformance_rate": 1.0 if schema_ok else 0.0,
        "ner_strict": {
            **_prf(strict_tp, strict_fp, strict_fn),
            "per_type": per_class(strict_per),
        },
        "ner_relaxed": {
            **_prf(relax_tp, relax_fp, relax_fn),
            "per_type": per_class(relax_per),
        },
        "relation": relation,
        "hallucination_rate": hallucination,
        "latency_ms": latency_ms,
        "kpi_targets": KPI_TARGETS,
    }


def aggregate_q1(case_reports: list[dict[str, Any]]) -> dict[str, Any]:
    if not case_reports:
        return {"cases": 0}
    schema_ok = sum(1 for c in case_reports if c.get("schema_ok"))
    strict_f1 = [c["ner_strict"]["f1"] for c in case_reports]
    relax_f1 = [c["ner_relaxed"]["f1"] for c in case_reports]
    re_micro = [c["relation"]["micro"]["f1"] for c in case_reports]
    re_macro = [c["relation"]["macro_f1"] for c in case_reports]
    hallu = [c["hallucination_rate"] for c in case_reports]
    direction = [c["relation"].get("directionality_accuracy", 1.0) for c in case_reports]
    latencies = [c["latency_ms"] for c in case_reports if c.get("latency_ms") is not None]

    def avg(values: list[float]) -> float:
        return sum(values) / len(values) if values else 0.0

    summary = {
        "cases": len(case_reports),
        "schema_conformance_rate": schema_ok / len(case_reports),
        "ner_strict_f1": avg(strict_f1),
        "ner_relaxed_f1": avg(relax_f1),
        "re_micro_f1": avg(re_micro),
        "re_macro_f1": avg(re_macro),
        "directionality_accuracy": avg(direction),
        "hallucination_rate": avg(hallu),
        "latency_ms_mean": avg(latencies) if latencies else None,
        "kpi_targets": KPI_TARGETS,
        "case_reports": case_reports,
    }
    return summary
