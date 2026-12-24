# -*- coding: utf-8 -*-
"""Unittest bộ điều phối rẽ nhánh Cold Start."""
from __future__ import annotations

import unittest

from pipeline.hard_flags import collect_hard_flags, detect_abstract_relations, detect_zero_anaphora
from pipeline.local_extractor import StubLocalExtractor
from pipeline.routing import (
    decide_entity_route,
    decide_relation_route,
    decide_route,
    route_extraction_items,
)


class RoutingTest(unittest.TestCase):
    def test_fast_path_when_high_confidence_no_flags(self) -> None:
        decision = decide_route(0.90, ())
        self.assertEqual(decision.branch, "fast_path")

    def test_arbiter_when_abstract_relation_even_if_high_p(self) -> None:
        decision = decide_route(0.90, ("abstract_relation",))
        self.assertEqual(decision.branch, "arbiter")

    def test_arbiter_when_mid_confidence(self) -> None:
        decision = decide_route(0.70, ())
        self.assertEqual(decision.branch, "arbiter")

    def test_hitl_when_low_confidence(self) -> None:
        decision = decide_route(0.40, ())
        self.assertEqual(decision.branch, "hitl")

    def test_hitl_beats_flags_when_p_below_half(self) -> None:
        decision = decide_route(0.49, ("zero_anaphora",))
        self.assertEqual(decision.branch, "hitl")

    def test_boundary_fast_path_at_085(self) -> None:
        self.assertEqual(decide_route(0.85, ()).branch, "fast_path")
        self.assertEqual(decide_route(0.849, ()).branch, "arbiter")

    def test_boundary_hitl_strict_below_050(self) -> None:
        self.assertEqual(decide_route(0.50, ()).branch, "arbiter")
        self.assertEqual(decide_route(0.499, ()).branch, "hitl")

    def test_confidence_out_of_range(self) -> None:
        with self.assertRaises(ValueError):
            decide_route(1.1, ())


class HardFlagsTest(unittest.TestCase):
    def test_zero_anaphora_heuristic(self) -> None:
        self.assertTrue(detect_zero_anaphora("Bèn lui quân về kinh."))
        self.assertFalse(detect_zero_anaphora("Trần Quốc Tuấn chỉ huy trận Bạch Đằng."))

    def test_abstract_relation(self) -> None:
        self.assertTrue(detect_abstract_relations(["CAUSED"]))
        self.assertFalse(detect_abstract_relations(["COMMANDED"]))

    def test_collect_flags_order(self) -> None:
        flags = collect_hard_flags("Bèn lui quân.", ["INFLUENCED_BY"])
        self.assertEqual(flags, ["zero_anaphora", "abstract_relation"])

    def test_unresolved_deixis_flag_routes_to_arbiter(self) -> None:
        flags = collect_hard_flags(
            "Bệ hạ hạ chiếu.",
            ["COMMANDED"],
            pronouns=[{"surface": "Bệ hạ", "kind": "title", "status": "FLAGGED"}],
        )
        self.assertEqual(flags, ["unresolved_deixis"])
        self.assertEqual(decide_route(0.92, flags).branch, "arbiter")


class StubLocalExtractorTest(unittest.TestCase):
    def test_stub_default_low_p(self) -> None:
        candidate = StubLocalExtractor().extract("Trần Quốc Tuấn chỉ huy trận.")
        self.assertEqual(candidate.confidence, 0.0)
        self.assertEqual(decide_route(candidate.confidence, candidate.hard_flags).branch, "hitl")

    def test_stub_with_forced_high_p(self) -> None:
        candidate = StubLocalExtractor(confidence=0.9).extract("Trần Quốc Tuấn chỉ huy trận.")
        self.assertEqual(decide_route(candidate.confidence, candidate.hard_flags).branch, "fast_path")


class ItemLevelRoutingTest(unittest.TestCase):
    def test_kb_anchored_entity_fast_path_at_075(self) -> None:
        self.assertEqual(decide_entity_route(0.76, kb_matched=True).branch, "fast_path")
        self.assertEqual(decide_entity_route(0.76, kb_matched=False).branch, "arbiter")
        self.assertEqual(decide_entity_route(0.76, kb_matched=True, hard_flags=("temporal_veto",)).branch, "arbiter")
        self.assertEqual(decide_entity_route(0.44, kb_matched=True).branch, "hitl")

    def test_g5_soft_vs_hard_flags(self) -> None:
        # Cờ mềm near_margin_alias: P >= 0.85 vẫn đi fast_path, P < 0.85 đi arbiter
        self.assertEqual(decide_entity_route(0.88, kb_matched=False, hard_flags=("near_margin_alias",)).branch, "fast_path")
        self.assertEqual(decide_entity_route(0.80, kb_matched=True, hard_flags=("near_margin_alias",)).branch, "arbiter")
        # Cờ cứng temporal_veto / ambiguous_title: kể cả P = 0.96 vẫn bắt buộc qua arbiter
        self.assertEqual(decide_entity_route(0.96, kb_matched=True, hard_flags=("temporal_veto",)).branch, "arbiter")
        self.assertEqual(decide_entity_route(0.96, kb_matched=True, hard_flags=("ambiguous_title",)).branch, "arbiter")

    def test_relation_requires_verified_endpoints_and_088(self) -> None:
        self.assertEqual(
            decide_relation_route(0.90, head_verified=True, tail_verified=True).branch,
            "fast_path",
        )
        self.assertEqual(
            decide_relation_route(0.90, head_verified=True, tail_verified=False).branch,
            "arbiter",
        )
        self.assertEqual(
            decide_relation_route(0.87, head_verified=True, tail_verified=True).branch,
            "arbiter",
        )
        self.assertEqual(
            decide_relation_route(0.95, head_verified=True, tail_verified=True, rule_violation="dist>220").branch,
            "reject",
        )

    def test_route_extraction_items_splits_cleanly(self) -> None:
        entities = [
            {"local_id": "p1", "entity_type": "Person", "start": 0, "end": 14, "confidence": 0.78},
            {"local_id": "e1", "entity_type": "Event", "start": 23, "end": 37, "confidence": 0.89},
            {"local_id": "l1", "entity_type": "Place", "start": 300, "end": 310, "confidence": 0.65},
            {"local_id": "p2", "entity_type": "Person", "start": 40, "end": 50, "confidence": 0.30},
        ]
        relations = [
            {"head_local_id": "p1", "relation_type": "COMMANDED", "tail_local_id": "e1", "confidence": 0.91},
            {"head_local_id": "e1", "relation_type": "LOCATED_IN", "tail_local_id": "l1", "confidence": 0.92},
            {"head_local_id": "p1", "relation_type": "PARTICIPATED_IN", "tail_local_id": "e1", "confidence": 0.70},
        ]
        plan = route_extraction_items(entities, relations, kb_matched_ids={"p1"})
        self.assertEqual(plan.summary()["fast_path_entities"], 2)  # p1 (KB 0.78) + e1 (new 0.89)
        self.assertEqual(plan.summary()["arbiter_entities"], 1)    # l1 (0.65)
        self.assertEqual(plan.summary()["hitl_entities"], 1)       # p2 (0.30)
        self.assertEqual(plan.summary()["fast_path_relations"], 1) # COMMANDED (0.91, both verified)
        self.assertEqual(plan.summary()["rejected_relations"], 1)  # LOCATED_IN dist > 220
        self.assertEqual(plan.summary()["arbiter_relations"], 1)   # PARTICIPATED_IN (0.70)


if __name__ == "__main__":
    unittest.main()
