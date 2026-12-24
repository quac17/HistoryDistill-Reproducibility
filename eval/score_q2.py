# -*- coding: utf-8 -*-
"""Chấm Quy trình 2: linking precision/recall/F1 và false merge rate."""
from __future__ import annotations

import time
from typing import Any, Callable

from eval.gold_models import KPI_TARGETS, ResolveGoldCase


def _f1(precision: float, recall: float) -> float:
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def score_resolve_cases(
    cases: list[ResolveGoldCase],
    predictions: list[dict[str, Any]] | None = None,
    resolve_fn: Callable[[ResolveGoldCase], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """predictions[i] có status, entity_id; hoặc resolve_fn(case) trả cùng dạng."""
    if predictions is None and resolve_fn is None:
        raise ValueError("Cần predictions hoặc resolve_fn")
    if predictions is not None and len(predictions) != len(cases):
        raise ValueError("predictions phải cùng số phần tử với cases")

    details = []
    latencies: list[float] = []
    tp = fp = fn = 0
    auto_decisions = 0
    false_merges = 0

    for index, case in enumerate(cases):
        started = time.perf_counter()
        if predictions is not None:
            pred = predictions[index]
        else:
            pred = resolve_fn(case)  # type: ignore[misc]
        elapsed_ms = (time.perf_counter() - started) * 1000
        latencies.append(elapsed_ms)

        status = pred.get("status")
        entity_id = pred.get("entity_id")
        row = {
            "case_id": case.case_id,
            "alias_name": case.alias_name,
            "expected_status": case.expected_status,
            "expected_entity_id": case.expected_entity_id,
            "pred_status": status,
            "pred_entity_id": entity_id,
            "latency_ms": elapsed_ms,
        }

        if status == "matched":
            auto_decisions += 1
            if case.expected_status == "matched" and entity_id == case.expected_entity_id:
                tp += 1
                row["outcome"] = "tp"
            else:
                fp += 1
                false_merges += 1
                row["outcome"] = "false_merge"
        else:
            # Hệ thống để riêng: không vào mẫu số precision.
            if case.expected_status == "matched":
                fn += 1
                row["outcome"] = "fn_flagged"
            else:
                row["outcome"] = "correctly_flagged"
        details.append(row)

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    false_merge_rate = false_merges / auto_decisions if auto_decisions else 0.0
    mean_latency = sum(latencies) / len(latencies) if latencies else None

    return {
        "cases": len(cases),
        "linking_precision": precision,
        "linking_recall": recall,
        "linking_f1": _f1(precision, recall),
        "false_merge_rate": false_merge_rate,
        "auto_decisions": auto_decisions,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "lookup_latency_ms_mean": mean_latency,
        "kpi_targets": KPI_TARGETS,
        "details": details,
        "accuracy_at_k": None,
        "b_cubed_f1": None,
        "temporal_disambiguation_accuracy": None,
    }
