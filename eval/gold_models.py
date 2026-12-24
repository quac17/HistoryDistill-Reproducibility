# -*- coding: utf-8 -*-
"""Schema gold cho Q1 (trích xuất) và Q2 (khử trùng lặp danh xưng)."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from schema.catalogs import EntityType, RelationType
from schema.extract import ExtractionResult

STRICT = ConfigDict(extra="forbid")


class GoldEntitySpan(BaseModel):
    model_config = STRICT
    entity_type: EntityType
    canonical_name: str = Field(min_length=1)
    start: int = Field(ge=0)
    end: int = Field(ge=0)
    local_id: str | None = None

    @model_validator(mode="after")
    def span_ok(self) -> "GoldEntitySpan":
        if self.end <= self.start:
            raise ValueError("end phải lớn hơn start")
        return self


class GoldRelation(BaseModel):
    model_config = STRICT
    head_local_id: str = Field(min_length=1)
    relation_type: RelationType
    tail_local_id: str = Field(min_length=1)
    quote: str = Field(min_length=1)
    start: int = Field(ge=0)
    end: int = Field(ge=0)
    role: str | None = None
    place_role: str | None = None
    title: str | None = None
    official_rank: str | None = None

    @model_validator(mode="after")
    def span_ok(self) -> "GoldRelation":
        if self.end - self.start != len(self.quote):
            raise ValueError("độ dài quote phải bằng end - start")
        return self


class ExtractGoldCase(BaseModel):
    model_config = STRICT
    case_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    entities: list[GoldEntitySpan]
    relations: list[GoldRelation] = Field(default_factory=list)


class ResolveGoldCase(BaseModel):
    model_config = STRICT
    case_id: str = Field(min_length=1)
    alias_name: str = Field(min_length=1)
    entity_type: EntityType | None = None
    expected_status: Literal["matched", "FLAGGED"]
    expected_entity_id: str | None = None

    @model_validator(mode="after")
    def expected_id(self) -> "ResolveGoldCase":
        if self.expected_status == "matched" and not self.expected_entity_id:
            raise ValueError("matched cần expected_entity_id")
        return self


class ExtractEvalRequest(BaseModel):
    model_config = STRICT
    gold: ExtractGoldCase
    prediction: ExtractionResult | None = None
    prediction_raw: dict | None = None
    latency_ms: float | None = Field(default=None, ge=0)


class ResolveEvalRequest(BaseModel):
    model_config = STRICT
    cases: list[ResolveGoldCase] = Field(default_factory=list)
    split: str | None = None
    use_live_resolve: bool = True


KPI_TARGETS = {
    "ner_strict_f1": 0.85,
    "ner_relaxed_f1": 0.90,
    "re_macro_f1": 0.80,
    "re_micro_f1": 0.85,
    "directionality_accuracy": 0.95,
    "hallucination_rate": 0.03,
    "schema_conformance_rate": 0.95,
    "linking_precision": 0.92,
    "linking_recall": 0.90,
    "false_merge_rate": 0.01,
    "lookup_latency_ms": 50.0,
}
