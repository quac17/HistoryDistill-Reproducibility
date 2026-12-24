# -*- coding: utf-8 -*-
"""Độ Thẩm quyền Tham chiếu của Nguồn (A_ref) theo công thức Rank-Order Centroid (ROC)."""
from __future__ import annotations

import math
from decimal import Decimal, ROUND_HALF_UP

CATEGORIES = frozenset({
    "PrimaryRecord",
    "OfficialHistory",
    "CurriculumStandard",
    "PrivateCompendium",
    "ModernSurvey",
    "UnofficialAccount",
    "FolkLegend",
})

TIER_SCORES = frozenset({
    Decimal("1.00"),
    Decimal("0.75"),
    Decimal("0.50"),
    Decimal("0.25"),
})

PROXIMITY_SCORES = frozenset({
    Decimal("1.00"),
    Decimal("0.67"),
    Decimal("0.33"),
})


def _decimal(value: Decimal | str | float) -> Decimal:
    return value if isinstance(value, Decimal) else Decimal(str(value))


def roc_weights(n: int) -> tuple[float, ...]:
    """Trọng số Rank-Order Centroid (Barron & Barrett, 1996): w_i = (1/N) * sum_{j=i..N} (1/j)."""
    if n < 1:
        raise ValueError("Số tiêu chí N phải >= 1")
    return tuple(
        sum(1.0 / j for j in range(i, n + 1)) / n
        for i in range(1, n + 1)
    )


def base_weight(tier_score: Decimal | str | float, proximity_score: Decimal | str | float) -> Decimal:
    """Bước 1 (ROC N=2, C1 > C2): A_ref = round(0.75 * S_tier + 0.25 * S_prox, 2)."""
    total = Decimal("0.75") * _decimal(tier_score) + Decimal("0.25") * _decimal(proximity_score)
    return total.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


reference_authority = base_weight


def evidence_support_score(edge_count: int, max_edge_count: int) -> float:
    """Sublinear TF Scaling (Manning et al., 2008): ln(1 + n) / ln(1 + n_max) thuộc [0, 1]."""
    if edge_count <= 0 or max_edge_count <= 0:
        return 0.0
    return min(1.0, math.log1p(edge_count) / math.log1p(max_edge_count))


def rank_score(
    authority_score: Decimal | str | float,
    context_match: Decimal | str | float = 1.0,
    evidence_support: Decimal | str | float = 0.0,
) -> Decimal:
    """Bước 2 (ROC N=3, A_ref > M_ctx > E_sup): RankScore = (11/18)*A_ref + (5/18)*M_ctx + (2/18)*E_sup."""
    a_ref = _decimal(authority_score)
    m_ctx = _decimal(context_match)
    e_sup = _decimal(evidence_support)
    numerator = Decimal("11") * a_ref + Decimal("5") * m_ctx + Decimal("2") * e_sup
    score = numerator / Decimal("18")
    return score.quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)


def claim_weight(weights: list[Decimal | str | float], independent_sources: int) -> Decimal:
    """W = min(1, max(A_ref) + 0.05 * (N - 1)). N là số bộ sử độc lập, không phải số đoạn."""
    if independent_sources < 1:
        raise ValueError("N phải từ 1")
    if not weights:
        raise ValueError("cần ít nhất một trọng số")
    total = max(_decimal(item) for item in weights) + Decimal("0.05") * (independent_sources - 1)
    capped = min(Decimal("1.00"), total)
    return capped.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
