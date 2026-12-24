# -*- coding: utf-8 -*-
"""Tầng cục bộ Cold Start: Protocol + stub (thay bằng PhoBERT ở Warm Stage)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Protocol, Sequence

from pipeline.hard_flags import collect_hard_flags


@dataclass
class LocalExtractionCandidate:
    confidence: float
    proposed_relation_types: list[str] = field(default_factory=list)
    hard_flags: list[str] = field(default_factory=list)
    raw_payload: dict | None = None


class LocalExtractor(Protocol):
    def extract(self, text: str) -> LocalExtractionCandidate:
        ...


class StubLocalExtractor:
    """Stub: P thấp mặc định → arbiter; có thể ghi đè bằng env EXTRACT_STUB_P."""

    def __init__(
        self,
        confidence: float | None = None,
        proposed_relation_types: Sequence[str] | None = None,
    ) -> None:
        if confidence is not None:
            self._confidence = float(confidence)
        else:
            env = os.environ.get("EXTRACT_STUB_P")
            self._confidence = float(env) if env is not None else 0.0
        self._relations = list(proposed_relation_types or ())

    def extract(self, text: str) -> LocalExtractionCandidate:
        flags = collect_hard_flags(text, self._relations)
        return LocalExtractionCandidate(
            confidence=self._confidence,
            proposed_relation_types=list(self._relations),
            hard_flags=flags,
            raw_payload=None,
        )
