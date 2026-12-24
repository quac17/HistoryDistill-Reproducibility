# -*- coding: utf-8 -*-
from __future__ import annotations

import unittest

from eval.gold_models import ExtractGoldCase, GoldEntitySpan, GoldRelation
from eval.score_q1 import score_extract_case
from schema.extract import parse_extraction


class ScoreQ1Test(unittest.TestCase):
    def test_strict_and_relation_match(self) -> None:
        text = "Hưng Đạo Vương chỉ huy trận trên sông Bạch Đằng"
        gold = ExtractGoldCase(
            case_id="smoke_1",
            text=text,
            entities=[
                GoldEntitySpan(
                    entity_type="Person",
                    canonical_name="Hưng Đạo Vương",
                    start=0,
                    end=14,
                    local_id="p1",
                ),
                GoldEntitySpan(
                    entity_type="Event",
                    canonical_name="trận trên sông Bạch Đằng",
                    start=23,
                    end=47,
                    local_id="e1",
                ),
            ],
            relations=[
                GoldRelation(
                    head_local_id="p1",
                    relation_type="COMMANDED",
                    tail_local_id="e1",
                    quote=text,
                    start=0,
                    end=47,
                ),
            ],
        )
        prediction = parse_extraction({
            "entities": [
                {
                    "local_id": "p1",
                    "entity_type": "Person",
                    "canonical_name": {
                        "value": "Hưng Đạo Vương",
                        "quote": "Hưng Đạo Vương",
                        "start": 0,
                        "end": 14,
                    },
                },
                {
                    "local_id": "e1",
                    "entity_type": "Event",
                    "canonical_name": {
                        "value": "trận trên sông Bạch Đằng",
                        "quote": "trận trên sông Bạch Đằng",
                        "start": 23,
                        "end": 47,
                    },
                    "event_type": {
                        "value": "MilitaryBattle",
                        "quote": "trận trên sông Bạch Đằng",
                        "start": 23,
                        "end": 47,
                    },
                },
            ],
            "relations": [
                {
                    "head_local_id": "p1",
                    "relation_type": "COMMANDED",
                    "tail_local_id": "e1",
                    "quote": text,
                    "start": 0,
                    "end": 47,
                },
            ],
        })
        report = score_extract_case(gold, prediction=prediction)
        self.assertTrue(report["schema_ok"])
        self.assertEqual(report["ner_strict"]["f1"], 1.0)
        self.assertEqual(report["relation"]["micro"]["f1"], 1.0)
        self.assertEqual(report["hallucination_rate"], 0.0)

    def test_place_role_counts_as_edge_attribute(self) -> None:
        text = "Lý Công Uẩn người ở làng Cổ Pháp"
        gold = ExtractGoldCase(
            case_id="resided",
            text=text,
            entities=[
                GoldEntitySpan(entity_type="Person", canonical_name="Lý Công Uẩn", start=0, end=11, local_id="p1"),
                GoldEntitySpan(entity_type="Place", canonical_name="Cổ Pháp", start=25, end=32, local_id="l1"),
            ],
            relations=[
                GoldRelation(
                    head_local_id="p1", relation_type="RESIDED_AT", tail_local_id="l1",
                    quote=text, start=0, end=32, place_role="HOMETOWN",
                ),
            ],
        )

        def predict(place_role: str):
            return parse_extraction({
                "entities": [
                    {"local_id": "p1", "entity_type": "Person", "canonical_name": {
                        "value": "Lý Công Uẩn", "quote": "Lý Công Uẩn", "start": 0, "end": 11}},
                    {"local_id": "l1", "entity_type": "Place", "canonical_name": {
                        "value": "Cổ Pháp", "quote": "Cổ Pháp", "start": 25, "end": 32}},
                ],
                "relations": [{
                    "head_local_id": "p1", "relation_type": "RESIDED_AT", "tail_local_id": "l1",
                    "quote": text, "start": 0, "end": 32, "place_role": place_role,
                }],
            })

        right = score_extract_case(gold, prediction=predict("HOMETOWN"))
        wrong = score_extract_case(gold, prediction=predict("RESIDENCE"))
        self.assertEqual(right["relation"]["micro"]["f1"], 1.0)
        self.assertEqual(right["relation"]["edge_attribute_accuracy"], 1.0)
        self.assertEqual(wrong["relation"]["edge_attribute_accuracy"], 0.0)

    def test_schema_failure(self) -> None:
        gold = ExtractGoldCase(
            case_id="bad",
            text="abc",
            entities=[
                GoldEntitySpan(
                    entity_type="Person",
                    canonical_name="a",
                    start=0,
                    end=1,
                    local_id="p1",
                ),
            ],
        )
        report = score_extract_case(gold, prediction_raw={"entities": [], "extra": 1})
        self.assertFalse(report["schema_ok"])


if __name__ == "__main__":
    unittest.main()
