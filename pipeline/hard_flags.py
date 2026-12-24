# -*- coding: utf-8 -*-
"""Cờ ca khó cho bộ điều phối rẽ nhánh (Cold Start + Standoff Coreference)."""
from __future__ import annotations

import re
from typing import Iterable, Sequence

# Quan hệ đòi hỏi suy luận trừu tượng / nhân quả (note V2).
ABSTRACT_RELATION_TYPES = frozenset({
    "CAUSED",
    "INFLUENCED_BY",
    "REBELLED_AGAINST",
})

# Heuristic khuyết chủ ngữ / mở mệnh đề bằng mẫu cổ văn phổ biến.
_ANAPHORA_PATTERNS = (
    re.compile(r"(?i)^\s*(bèn|lại\s+sai|ông\s+bèn|rồi\s+bèn)\b"),
    re.compile(r"(?i)(?<=[\.\!\?…]\s)(bèn|lại\s+sai|ông\s+bèn)\b"),
    re.compile(r"(?i)^\s*(lui\s+quân|lui\s+binh|sai\s+người)\b"),
)


def detect_zero_anaphora(text: str) -> bool:
    """True nếu đoạn có dấu hiệu khuyết chủ ngữ theo heuristic Cold Start."""
    if not text or not text.strip():
        return False
    for pattern in _ANAPHORA_PATTERNS:
        if pattern.search(text):
            return True
    return False


def detect_abstract_relations(relation_types: Iterable[str]) -> bool:
    """True nếu có ít nhất một quan hệ trừu tượng trong danh sách đề xuất."""
    for name in relation_types:
        if name in ABSTRACT_RELATION_TYPES:
            return True
    return False


def detect_unresolved_deixis(pronouns: Sequence[dict] | None) -> bool:
    """True nếu còn bất kỳ từ chỉ trỏ / tước hiệu nào ở trạng thái FLAGGED cần AI Verify Path phân xử."""
    if not pronouns:
        return False
    return any(item.get("status") == "FLAGGED" for item in pronouns)


def collect_hard_flags(
    text: str,
    proposed_relation_types: Sequence[str] | None = None,
    pronouns: Sequence[dict] | None = None,
) -> list[str]:
    """Gom cờ ca khó theo thứ tự ổn định để kiểm thử và đẩy ca mơ hồ sang nhánh AI Verify Path."""
    flags: list[str] = []
    if detect_zero_anaphora(text):
        flags.append("zero_anaphora")
    if detect_abstract_relations(proposed_relation_types or ()):
        flags.append("abstract_relation")
    if detect_unresolved_deixis(pronouns):
        flags.append("unresolved_deixis")
    return flags
