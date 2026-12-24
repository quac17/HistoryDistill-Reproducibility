# -*- coding: utf-8 -*-
"""Bộ điều phối rẽ nhánh theo độ tin cậy (Cold Start)."""
from __future__ import annotations

from dataclasses import dataclass, field
import re
import unicodedata
from typing import Any, Mapping, Sequence

# Ngưỡng điều phối cấp chunk (giữ tương thích ngược với Cold Start V2)
FAST_PATH_MIN = 0.85
HITL_MAX = 0.50  # P < HITL_MAX → hitl

# Ngưỡng điều phối tách tầng (Item-Level & KB-Anchored cho V10-AL+ / F1_ver3)
ITEM_HITL_MAX = 0.45
NER_KB_FAST_MIN = 0.75
NER_NEW_FAST_MIN = 0.85
RE_FAST_MIN = 0.88
RE_KB_FAST_MIN = 0.82  # F1_ver3: KB-Anchored Relation Fast-Path khi cặp quan hệ đã có trong KB VERIFIED
MAX_LOCATED_IN_CHAR_DIST = 220

# Cờ mềm G5 (cận điểm Margin Gate trên danh xưng không mơ hồ): chỉ nâng ngưỡng Fast-Path lên 0.85, không ép qua Arbiter nếu P >= 0.85
SOFT_G5_FLAGS: frozenset[str] = frozenset({"near_margin_alias"})

# F1_ver3: Danh từ chung phiếm chỉ không cho đi Fast-Path trực tiếp (gửi Arbiter lọc/kiểm chứng)
GENERIC_COMMON_SURFACES: frozenset[str] = frozenset({
    "quan",
    "quan ta",
    "quan quan",
    "quan linh",
    "nguoi",
    "ho",
    "be toi",
    "cac be toi",
    "noi",
    "khach",
    "ba con",
    "nhan dan",
})
_OCR_TRAILING_DIGIT_RE = re.compile(r"[A-Za-zÀ-ỹà-ỹ][0-9]{1,2}$")


def _strip_diacritics_lower(s: str) -> str:
    s = s.replace("đ", "d").replace("Đ", "d")
    nkfd = unicodedata.normalize("NFD", s)
    cleaned = "".join(ch for ch in nkfd if unicodedata.category(ch) != "Mn")
    return " ".join(re.sub(r"[^\w\s]", " ", cleaned.lower()).split())


def _check_entity_quality_flags(ent: Mapping[str, Any]) -> tuple[str, ...]:
    """Bộ lọc chất lượng thực thể 0-token (F1_ver3) chống lọt Event cụt, nhiễu OCR chú thích và danh từ phiếm chỉ vào Fast-Path."""
    etype = str(ent.get("entity_type") or "")
    canon = ent.get("canonical_name")
    name = str(canon.get("value") if isinstance(canon, Mapping) else (canon or "")).strip()
    if not name:
        return ()
    out: list[str] = []
    if etype == "Event" and len(name.split()) <= 2:
        out.append("short_event_span")
    if _OCR_TRAILING_DIGIT_RE.search(name):
        out.append("ocr_footnote_noise")
    if _strip_diacritics_lower(name) in GENERIC_COMMON_SURFACES:
        out.append("generic_common_noun")
    return tuple(out)


@dataclass(frozen=True)
class RoutingDecision:
    branch: str  # fast_path | arbiter | hitl | reject
    confidence: float
    hard_flags: tuple[str, ...] = field(default_factory=tuple)
    reason: str = ""


@dataclass(frozen=True)
class ItemRoutingPlan:
    """Kết quả điều phối tách tầng cho từng thực thể và quan hệ trong một chunk."""

    fast_path_entities: tuple[dict[str, Any], ...] = ()
    arbiter_entities: tuple[dict[str, Any], ...] = ()
    hitl_entities: tuple[dict[str, Any], ...] = ()
    fast_path_relations: tuple[dict[str, Any], ...] = ()
    arbiter_relations: tuple[dict[str, Any], ...] = ()
    hitl_relations: tuple[dict[str, Any], ...] = ()
    rejected_relations: tuple[dict[str, Any], ...] = ()

    @property
    def needs_arbiter(self) -> bool:
        return bool(self.arbiter_entities or self.arbiter_relations)

    @property
    def needs_hitl(self) -> bool:
        return bool(self.hitl_entities or self.hitl_relations)

    def summary(self) -> dict[str, int]:
        return {
            "fast_path_entities": len(self.fast_path_entities),
            "arbiter_entities": len(self.arbiter_entities),
            "hitl_entities": len(self.hitl_entities),
            "fast_path_relations": len(self.fast_path_relations),
            "arbiter_relations": len(self.arbiter_relations),
            "hitl_relations": len(self.hitl_relations),
            "rejected_relations": len(self.rejected_relations),
        }


def decide_route(
    confidence: float,
    hard_flags: Sequence[str] | None = None,
) -> RoutingDecision:
    """Chọn nhánh theo ngưỡng note V2 và cờ ca khó.

    Thứ tự: HITL (P < 0.50) → arbiter (cờ khó hoặc P < 0.85) → fast_path.
    """
    flags = tuple(hard_flags or ())
    p = float(confidence)
    if p < 0.0 or p > 1.0:
        raise ValueError("confidence phải nằm trong [0.0, 1.0]")

    if p < HITL_MAX:
        return RoutingDecision(
            branch="hitl",
            confidence=p,
            hard_flags=flags,
            reason="P < 0.50: chưa đủ chắc thì để riêng",
        )
    if flags or p < FAST_PATH_MIN:
        parts: list[str] = []
        if flags:
            parts.append("cờ ca khó: " + ", ".join(flags))
        if p < FAST_PATH_MIN:
            parts.append("P < 0.85")
        return RoutingDecision(
            branch="arbiter",
            confidence=p,
            hard_flags=flags,
            reason="; ".join(parts) if parts else "arbiter",
        )
    return RoutingDecision(
        branch="fast_path",
        confidence=p,
        hard_flags=flags,
        reason="P >= 0.85 và không cờ ca khó",
    )



def decide_entity_route(
    confidence: float,
    *,
    kb_matched: bool = False,
    hard_flags: Sequence[str] | None = None,
) -> RoutingDecision:
    """Điều phối 3 nhánh ở cấp thực thể (KB-Anchored Fast-Path + phân biệt cờ cứng/mềm G5).

    - P < 0.45 → hitl
    - Có cờ cứng (temporal_veto, ambiguous_title, ambiguous_alias...) → arbiter
    - Chỉ có cờ mềm (near_margin_alias): không hưởng ngưỡng KB 0.75, nhưng nếu P >= 0.85 vẫn đi fast_path
    - Khớp KB G5 (exact/alias) và không cờ → fast_path khi P >= 0.75
    - Thực thể mới (chưa khớp KB) và không cờ → fast_path khi P >= 0.85
    - Còn lại → arbiter
    """
    flags = tuple(hard_flags or ())
    blocking_flags = tuple(f for f in flags if f not in SOFT_G5_FLAGS)
    soft_flags = tuple(f for f in flags if f in SOFT_G5_FLAGS)
    p = float(confidence)
    if p < 0.0 or p > 1.0:
        raise ValueError("confidence phải nằm trong [0.0, 1.0]")

    if p < ITEM_HITL_MAX:
        return RoutingDecision(
            branch="hitl",
            confidence=p,
            hard_flags=flags,
            reason=f"P_NER < {ITEM_HITL_MAX:.2f}: đẩy hàng đợi chuyên gia (HITL)",
        )
    if blocking_flags:
        return RoutingDecision(
            branch="arbiter",
            confidence=p,
            hard_flags=flags,
            reason="cờ cứng G5/ca khó: " + ", ".join(blocking_flags),
        )
    if soft_flags:
        if p >= NER_NEW_FAST_MIN:
            return RoutingDecision(
                branch="fast_path",
                confidence=p,
                hard_flags=flags,
                reason=f"P_NER >= {NER_NEW_FAST_MIN:.2f} (chỉ có cờ mềm: {', '.join(soft_flags)})",
            )
        return RoutingDecision(
            branch="arbiter",
            confidence=p,
            hard_flags=flags,
            reason=f"cờ mềm G5 ({', '.join(soft_flags)}) và P_NER < {NER_NEW_FAST_MIN:.2f}",
        )
    fast_thr = NER_KB_FAST_MIN if kb_matched else NER_NEW_FAST_MIN
    if p >= fast_thr:
        tag = "khớp KB G5" if kb_matched else "thực thể mới"
        return RoutingDecision(
            branch="fast_path",
            confidence=p,
            hard_flags=flags,
            reason=f"P_NER >= {fast_thr:.2f} ({tag}) và không cờ ca khó",
        )
    return RoutingDecision(
        branch="arbiter",
        confidence=p,
        hard_flags=flags,
        reason=f"P_NER trong [{ITEM_HITL_MAX:.2f}, {fast_thr:.2f}): gửi Arbiter kiểm chứng",
    )


def decide_relation_route(
    confidence: float,
    *,
    head_verified: bool = False,
    tail_verified: bool = False,
    kb_relation_matched: bool = False,
    hard_flags: Sequence[str] | None = None,
    rule_violation: str | None = None,
) -> RoutingDecision:
    """Điều phối 3 nhánh ở cấp quan hệ + Tầng 0 lọc quy tắc cứng (0 token).

    - Vi phạm Tầng 0 (distance/temporal/domain/hitl_endpoint) → reject (loại trực tiếp, 0 token LLM)
    - P < 0.45 → hitl
    - F1_ver3 KB-Anchored Fast-Path: cả 2 đầu VERIFIED, không cờ cứng, P >= 0.82 (nếu khớp KB) hoặc P >= 0.88 (mới) → fast_path
    - Còn lại → arbiter
    """
    flags = tuple(hard_flags or ())
    p = float(confidence)
    if p < 0.0 or p > 1.0:
        raise ValueError("confidence phải nằm trong [0.0, 1.0]")

    if rule_violation:
        return RoutingDecision(
            branch="reject",
            confidence=p,
            hard_flags=flags,
            reason=f"Tầng 0 loại trực tiếp: {rule_violation}",
        )
    if p < ITEM_HITL_MAX:
        return RoutingDecision(
            branch="hitl",
            confidence=p,
            hard_flags=flags,
            reason=f"P_RE < {ITEM_HITL_MAX:.2f}: đẩy hàng đợi chuyên gia (HITL)",
        )
    if flags:
        return RoutingDecision(
            branch="arbiter",
            confidence=p,
            hard_flags=flags,
            reason="cờ ca khó: " + ", ".join(flags),
        )
    re_fast_thr = RE_KB_FAST_MIN if kb_relation_matched else RE_FAST_MIN
    if head_verified and tail_verified and p >= re_fast_thr:
        tag = "khớp KB RE" if kb_relation_matched else "quan hệ mới"
        return RoutingDecision(
            branch="fast_path",
            confidence=p,
            hard_flags=flags,
            reason=f"P_RE >= {re_fast_thr:.2f} ({tag}), 2 đầu thực thể VERIFIED và không cờ ca khó",
        )
    parts: list[str] = []
    if not (head_verified and tail_verified):
        parts.append("thực thể đầu/cuối chưa VERIFIED")
    if p < re_fast_thr:
        parts.append(f"P_RE < {re_fast_thr:.2f}")
    return RoutingDecision(
        branch="arbiter",
        confidence=p,
        hard_flags=flags,
        reason="; ".join(parts) if parts else "arbiter",
    )


def _entity_span(entity: Mapping[str, Any]) -> tuple[int | None, int | None]:
    if "start" in entity and "end" in entity:
        return int(entity["start"]), int(entity["end"])
    canon = entity.get("canonical_name")
    if isinstance(canon, Mapping) and "start" in canon and "end" in canon:
        return int(canon["start"]), int(canon["end"])
    return None, None


def _check_relation_layer0_rule(
    rel: Mapping[str, Any],
    entities_by_id: Mapping[str, Mapping[str, Any]],
) -> str | None:
    """Bộ lọc Tầng 0 miễn phí trước khi gọi LLM Arbiter."""
    head_id = str(rel.get("head_local_id") or rel.get("head_id") or "")
    tail_id = str(rel.get("tail_local_id") or rel.get("tail_id") or "")
    rel_type = str(rel.get("relation_type") or rel.get("type") or "")

    if not head_id or not tail_id or head_id == tail_id:
        return "self_loop_or_missing_endpoint"
    head = entities_by_id.get(head_id)
    tail = entities_by_id.get(tail_id)
    if head is None or tail is None:
        return "endpoint_not_found"

    if rel_type == "LOCATED_IN":
        h_start, h_end = _entity_span(head)
        t_start, t_end = _entity_span(tail)
        if None not in (h_start, h_end, t_start, t_end):
            dist = max(0, max(int(t_start) - int(h_end), int(h_start) - int(t_end)))
            if dist > MAX_LOCATED_IN_CHAR_DIST:
                return f"located_in_char_dist={dist}>{MAX_LOCATED_IN_CHAR_DIST}"
    return None


def route_extraction_items(
    entities: Sequence[Mapping[str, Any]],
    relations: Sequence[Mapping[str, Any]],
    *,
    kb_matched_ids: set[str] | None = None,
    kb_matched_relation_indices: set[int] | None = None,
    entity_flags: Mapping[str, Sequence[str]] | None = None,
    relation_flags: Mapping[int, Sequence[str]] | None = None,
    enable_quality_gate: bool = True,
) -> ItemRoutingPlan:
    """Phân luồng tách tầng cho toàn bộ thực thể và quan hệ của một chunk (F1_ver3)."""
    kb_ids = kb_matched_ids or set()
    kb_rel_idxs = kb_matched_relation_indices or set()
    e_flags_map = entity_flags or {}
    r_flags_map = relation_flags or {}

    fast_e: list[dict[str, Any]] = []
    arb_e: list[dict[str, Any]] = []
    hitl_e: list[dict[str, Any]] = []
    verified_ids: set[str] = set()
    hitl_ent_ids: set[str] = set()
    entities_by_id: dict[str, Mapping[str, Any]] = {}

    for idx, ent in enumerate(entities):
        eid = str(ent.get("local_id") or ent.get("entity_id") or f"e{idx}")
        entities_by_id[eid] = ent
        conf = float(ent.get("confidence", 0.0))
        base_flags = list(e_flags_map.get(eid) or ent.get("hard_flags") or ())
        if enable_quality_gate:
            for qf in _check_entity_quality_flags(ent):
                if qf not in base_flags:
                    base_flags.append(qf)
        flags = tuple(base_flags)
        kb_ok = bool(ent.get("kb_matched") or (eid in kb_ids))
        decision = decide_entity_route(conf, kb_matched=kb_ok, hard_flags=flags)
        enriched = dict(ent)
        enriched["routing"] = {
            "branch": decision.branch,
            "confidence": decision.confidence,
            "hard_flags": list(decision.hard_flags),
            "reason": decision.reason,
        }
        if decision.branch == "fast_path":
            fast_e.append(enriched)
            verified_ids.add(eid)
        elif decision.branch == "arbiter":
            arb_e.append(enriched)
        else:
            hitl_e.append(enriched)
            hitl_ent_ids.add(eid)

    fast_r: list[dict[str, Any]] = []
    arb_r: list[dict[str, Any]] = []
    hitl_r: list[dict[str, Any]] = []
    rej_r: list[dict[str, Any]] = []

    for idx, rel in enumerate(relations):
        head_id = str(rel.get("head_local_id") or rel.get("head_id") or "")
        tail_id = str(rel.get("tail_local_id") or rel.get("tail_id") or "")
        conf = float(rel.get("confidence", 0.0))
        flags = tuple(r_flags_map.get(idx) or rel.get("hard_flags") or ())
        violation = _check_relation_layer0_rule(rel, entities_by_id)
        if violation is None and (head_id in hitl_ent_ids or tail_id in hitl_ent_ids):
            # F1_ver3: không gửi quan hệ lên Arbiter nếu một đầu thực thể đã ở nhánh HITL (0 token lãng phí!)
            violation = "endpoint_in_hitl"
        decision = decide_relation_route(
            conf,
            head_verified=(head_id in verified_ids),
            tail_verified=(tail_id in verified_ids),
            kb_relation_matched=(idx in kb_rel_idxs),
            hard_flags=flags,
            rule_violation=violation,
        )
        enriched = dict(rel)
        enriched["routing"] = {
            "branch": decision.branch,
            "confidence": decision.confidence,
            "hard_flags": list(decision.hard_flags),
            "reason": decision.reason,
        }
        if decision.branch == "reject":
            rej_r.append(enriched)
        elif decision.branch == "fast_path":
            fast_r.append(enriched)
        elif decision.branch == "arbiter":
            arb_r.append(enriched)
        else:
            hitl_r.append(enriched)

    return ItemRoutingPlan(
        fast_path_entities=tuple(fast_e),
        arbiter_entities=tuple(arb_e),
        hitl_entities=tuple(hitl_e),
        fast_path_relations=tuple(fast_r),
        arbiter_relations=tuple(arb_r),
        hitl_relations=tuple(hitl_r),
        rejected_relations=tuple(rej_r),
    )
