# -*- coding: utf-8 -*-
from __future__ import annotations

import unittest

from eval.gold_models import ResolveGoldCase
from eval.score_q2 import score_resolve_cases


class ScoreQ2Test(unittest.TestCase):
    def test_precision_excludes_flagged(self) -> None:
        cases = [
            ResolveGoldCase(
                case_id="r1",
                alias_name="Hưng Đạo Vương",
                expected_status="matched",
                expected_entity_id="P00001",
            ),
            ResolveGoldCase(
                case_id="r2",
                alias_name="Thượng hoàng",
                expected_status="FLAGGED",
            ),
            ResolveGoldCase(
                case_id="r3",
                alias_name="Tiết chế",
                expected_status="matched",
                expected_entity_id="P00001",
            ),
        ]
        predictions = [
            {"status": "matched", "entity_id": "P00001"},
            {"status": "FLAGGED", "entity_id": None},
            {"status": "matched", "entity_id": "P00002"},
        ]
        report = score_resolve_cases(cases, predictions=predictions)
        self.assertEqual(report["tp"], 1)
        self.assertEqual(report["fp"], 1)
        self.assertEqual(report["fn"], 0)
        self.assertAlmostEqual(report["linking_precision"], 0.5)
        self.assertAlmostEqual(report["false_merge_rate"], 0.5)


if __name__ == "__main__":
    unittest.main()
