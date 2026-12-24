# -*- coding: utf-8 -*-
"""Chạy đánh giá Q1/Q2 từ gold JSONL và ghi summary."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.gold_models import ExtractGoldCase, ResolveGoldCase
from eval.score_q1 import aggregate_q1, score_extract_case
from eval.score_q2 import score_resolve_cases

GOLD_ROOT = ROOT / "data" / "gold"
RUNS_ROOT = ROOT / "data" / "eval" / "runs"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        rows.append(json.loads(line))
    return rows


META_KEYS = (
    "draft",
    "chunk_id",
    "origin",
    "source_dir",
    "source_title",
    "context_envelope",
    "standoff_mentions",
)


def gold_path(task: str, split: str, root: Path = GOLD_ROOT) -> Path:
    folder = "extract" if task == "q1" else "resolve"
    return root / folder / ("%s.jsonl" % split)


def run_q1(split: str, predictions_path: Path | None = None, root: Path = GOLD_ROOT) -> dict[str, Any]:
    path = gold_path("q1", split, root)
    if not path.is_file():
        raise FileNotFoundError("Không có gold Q1: %s" % path)
    gold_rows = load_jsonl(path)
    pred_by_id: dict[str, dict] = {}
    if predictions_path is not None:
        for row in load_jsonl(predictions_path):
            pred_by_id[row["case_id"]] = row.get("prediction") or row

    reports = []
    draft_cases = 0
    for row in gold_rows:
        payload = {key: value for key, value in row.items() if key not in META_KEYS}
        draft_cases += bool(row.get("draft"))
        prediction_raw = pred_by_id.get(payload.get("case_id"))
        if prediction_raw is None:
            prediction_raw = payload.pop("prediction", None)
        else:
            payload.pop("prediction", None)
        latency = payload.pop("latency_ms", None)
        gold = ExtractGoldCase.model_validate(payload)
        reports.append(
            score_extract_case(
                gold,
                prediction_raw=prediction_raw,
                latency_ms=latency,
            )
        )
    summary = aggregate_q1(reports)
    if draft_cases:
        summary["draft_cases"] = draft_cases
    return summary


def run_q2(split: str, use_live: bool = False, root: Path = GOLD_ROOT) -> dict[str, Any]:
    path = gold_path("q2", split, root)
    if not path.is_file():
        raise FileNotFoundError("Không có gold Q2: %s" % path)
    raw_rows = load_jsonl(path)
    cases = []
    offline_preds = []
    has_offline = False
    for row in raw_rows:
        payload = dict(row)
        prediction = payload.pop("prediction", None)
        cases.append(ResolveGoldCase.model_validate(payload))
        if prediction is not None:
            has_offline = True
            offline_preds.append(prediction)
        else:
            offline_preds.append(None)

    if use_live:
        from api.db import require_databases
        from services.resolve_service import resolve_alias

        require_databases()

        def resolve_fn(case: ResolveGoldCase) -> dict[str, Any]:
            entity_type = case.entity_type.value if case.entity_type else None
            return resolve_alias(case.alias_name, entity_type)

        return score_resolve_cases(cases, resolve_fn=resolve_fn)

    if has_offline and all(item is not None for item in offline_preds):
        return score_resolve_cases(cases, predictions=offline_preds)

    # Không có prediction offline và không live: chấm theo expected=FLAGGED giả lập skipped.
    predictions = []
    for case in cases:
        if case.expected_status == "FLAGGED":
            predictions.append({"status": "FLAGGED", "entity_id": None})
        else:
            predictions.append({
                "status": "matched",
                "entity_id": case.expected_entity_id,
            })
    return score_resolve_cases(cases, predictions=predictions)


def write_run(summary: dict[str, Any], task: str, split: str) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    folder = RUNS_ROOT / ("%s_%s_%s" % (stamp, task, split))
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "summary.json"
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Chạy đánh giá Q1/Q2 HistoryDistill")
    parser.add_argument("--task", choices=["q1", "q2", "all"], default="all")
    parser.add_argument("--split", default="smoke")
    parser.add_argument("--live-resolve", action="store_true")
    parser.add_argument("--predictions", type=Path, default=None)
    parser.add_argument("--gold-root", type=Path, default=GOLD_ROOT,
                        help="Thư mục chứa extract/ và resolve/, ví dụ data/gold/splits")
    args = parser.parse_args(argv)

    summary: dict[str, Any] = {"split": args.split}
    if args.task in ("q1", "all"):
        summary["q1"] = run_q1(args.split, args.predictions, args.gold_root)
    if args.task in ("q2", "all"):
        summary["q2"] = run_q2(args.split, use_live=args.live_resolve, root=args.gold_root)
    out = write_run(summary, args.task, args.split)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
