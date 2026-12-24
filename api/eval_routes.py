# -*- coding: utf-8 -*-
"""Endpoint đánh giá Q1/Q2 trên cùng HistoryDistill."""
from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from api.db import DatabaseDown, require_databases
from api.dto import ErrorResponse
from eval.gold_models import ExtractEvalRequest, ResolveEvalRequest, ResolveGoldCase
from eval.runner import run_q1, run_q2, write_run
from eval.score_q1 import score_extract_case
from eval.score_q2 import score_resolve_cases
from services.resolve_service import resolve_alias

router = APIRouter(prefix="/eval")
STRICT = ConfigDict(extra="forbid")


def error(status: int, code: str, message: str) -> JSONResponse:
    body = ErrorResponse(code=code, message=message)
    return JSONResponse(status_code=status, content=body.model_dump())


class EvalRunRequest(BaseModel):
    model_config = STRICT
    task: Literal["q1", "q2", "all"] = "all"
    split: str = Field(default="smoke", min_length=1)
    live_resolve: bool = False


@router.post("/extract")
def eval_extract(body: ExtractEvalRequest) -> dict[str, Any]:
    report = score_extract_case(
        body.gold,
        prediction=body.prediction,
        prediction_raw=body.prediction_raw,
        latency_ms=body.latency_ms,
    )
    return report


@router.post("/resolve")
def eval_resolve(body: ResolveEvalRequest) -> dict[str, Any]:
    cases = list(body.cases)
    if body.split:
        try:
            from eval.runner import gold_path, load_jsonl

            path = gold_path("q2", body.split)
            cases = []
            for row in load_jsonl(path):
                payload = dict(row)
                payload.pop("prediction", None)
                cases.append(ResolveGoldCase.model_validate(payload))
        except FileNotFoundError as exc:
            return error(404, "not_found", str(exc))
    if not cases:
        return error(422, "schema", "Cần cases hoặc split")

    if body.use_live_resolve:
        try:
            require_databases()
        except DatabaseDown as exc:
            return error(503, "database_down", exc.message)

        def resolve_fn(case: ResolveGoldCase) -> dict[str, Any]:
            entity_type = case.entity_type.value if case.entity_type else None
            return resolve_alias(case.alias_name, entity_type)

        return score_resolve_cases(cases, resolve_fn=resolve_fn)

    offline = []
    for case in cases:
        offline.append({
            "status": "matched" if case.expected_status == "matched" else "FLAGGED",
            "entity_id": case.expected_entity_id,
        })
    return score_resolve_cases(cases, predictions=offline)


@router.post("/run")
def eval_run(body: EvalRunRequest) -> dict[str, Any]:
    summary: dict[str, Any] = {"split": body.split, "task": body.task}
    try:
        if body.task in ("q1", "all"):
            summary["q1"] = run_q1(body.split)
        if body.task in ("q2", "all"):
            summary["q2"] = run_q2(body.split, use_live=body.live_resolve)
    except FileNotFoundError as exc:
        return error(404, "not_found", str(exc))
    except DatabaseDown as exc:
        return error(503, "database_down", exc.message)
    path = write_run(summary, body.task, body.split)
    summary["run_path"] = str(path)
    return summary
