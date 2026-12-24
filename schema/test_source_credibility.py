# -*- coding: utf-8 -*-
"""Danh mục 10 bộ sử và công thức Độ Thẩm quyền Tham chiếu của Nguồn (ROC)."""
from __future__ import annotations

import json
import unittest
from decimal import Decimal
from pathlib import Path

from schema.catalogs import SourcePerspective
from schema.source_credibility import (
    CATEGORIES,
    PROXIMITY_SCORES,
    TIER_SCORES,
    base_weight,
    claim_weight,
    evidence_support_score,
    rank_score,
    roc_weights,
)

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "data" / "init_source_credibility.json"

EXPECTED = [
    ("SRC0001", "Đại Việt sử ký toàn thư", "OfficialHistory", "1.00", "0.67", "0.92", False),
    ("SRC0002", "Lam Sơn thực lục", "OfficialHistory", "1.00", "1.00", "1.00", False),
    ("SRC0003", "Việt Nam sử lược", "ModernSurvey", "0.75", "0.33", "0.65", False),
    ("SRC0004", "Châu bản và văn bia thời Lý - Trần - Nguyễn", "PrimaryRecord", "1.00", "1.00", "1.00", True),
    ("SRC0005", "Đại Nam thực lục", "OfficialHistory", "1.00", "1.00", "1.00", True),
    ("SRC0006", "Việt sử lược", "OfficialHistory", "1.00", "0.67", "0.92", True),
    ("SRC0007", "Khâm định Việt sử thông giám cương mục", "OfficialHistory", "1.00", "0.67", "0.92", True),
    ("SRC0008", "Lịch triều hiến chương loại chí", "PrivateCompendium", "0.75", "0.67", "0.73", True),
    ("SRC0009", "Việt điện u linh tập", "UnofficialAccount", "0.50", "0.33", "0.46", True),
    ("SRC0010", "Lĩnh Nam chích quái", "FolkLegend", "0.25", "0.33", "0.27", True),
]


class SourceCredibilityTest(unittest.TestCase):
    def test_roc_closed_form_weights(self) -> None:
        w2 = roc_weights(2)
        self.assertAlmostEqual(w2[0], 0.75, places=6)
        self.assertAlmostEqual(w2[1], 0.25, places=6)
        w3 = roc_weights(3)
        self.assertAlmostEqual(w3[0], 11.0 / 18.0, places=6)
        self.assertAlmostEqual(w3[1], 5.0 / 18.0, places=6)
        self.assertAlmostEqual(w3[2], 2.0 / 18.0, places=6)

    def test_catalog_matches_the_ten_assigned_roc_scores(self) -> None:
        rows = json.loads(CATALOG.read_text(encoding="utf-8"))["sources"]
        self.assertEqual(len(rows), 10)
        for row, expected in zip(rows, EXPECTED):
            source_id, name, category, tier, proximity, weight, register = expected
            self.assertEqual(row["source_id"], source_id)
            self.assertEqual(row["canonical_name"], name)
            self.assertEqual(row["source_category"], category)
            self.assertIn(row["source_category"], CATEGORIES)
            self.assertIn(row["source_perspective"], {item.value for item in SourcePerspective})
            self.assertEqual(row["register_entity"], register)
            self.assertEqual(base_weight(row["tier_score"], row["proximity_score"]), Decimal(weight))
            self.assertEqual(Decimal(tier), Decimal(str(row["tier_score"])))
            self.assertEqual(Decimal(proximity), Decimal(str(row["proximity_score"])))
            self.assertIn(Decimal(tier), TIER_SCORES)
            self.assertIn(Decimal(proximity), PROXIMITY_SCORES)

    def test_non_inversion_property_official_vs_folk(self) -> None:
        # Ngay cả khi Chính sử/SGK (A_ref >= 0.83) có ít đoạn văn nhất (E_sup -> 0)
        # và Dã sử/Truyền thuyết (A_ref <= 0.46) có nhiều đoạn văn nhất (E_sup = 1.0),
        # Chính sử/SGK vẫn luôn có RankScore cao hơn.
        min_official_or_textbook_score = rank_score("0.83", context_match="1.0", evidence_support="0.05")
        max_unofficial_folk_score = rank_score("0.46", context_match="1.0", evidence_support="1.00")
        self.assertGreater(min_official_or_textbook_score, max_unofficial_folk_score)
        self.assertAlmostEqual(evidence_support_score(10, 10), 1.0, places=6)

    def test_claim_weight_adds_a_bonus_per_extra_source_and_caps_at_one(self) -> None:
        self.assertEqual(claim_weight(["0.92"], 2), Decimal("0.97"))
        self.assertEqual(claim_weight(["0.92", "0.27"], 2), Decimal("0.97"))
        self.assertEqual(claim_weight(["0.99"], 3), Decimal("1.00"))
        with self.assertRaises(ValueError):
            claim_weight(["0.92"], 0)
        with self.assertRaises(ValueError):
            claim_weight([], 1)
