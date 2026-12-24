# -*- coding: utf-8 -*-
"""Kiểm schema trích xuất: danh mục, cặp đầu-đuôi, role và câu trích."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from common import RELATION_PAIRS as COMMON_PAIRS  # noqa: E402
from schema.catalogs import RELATION_PAIRS  # noqa: E402
from schema.extract import parse_extraction  # noqa: E402


def cited(value, quote, start=0):
    return {"value": value, "quote": quote, "start": start, "end": start + len(quote)}


def person(local_id="p1", name="Trần Quốc Tuấn"):
    return {
        "local_id": local_id,
        "entity_type": "Person",
        "canonical_name": cited(name, name),
        "historical_role_class": cited("MilitaryCommander", name),
    }


def event(local_id="e1"):
    quote = "trận Bạch Đằng"
    return {
        "local_id": local_id,
        "entity_type": "Event",
        "canonical_name": cited("Trận Bạch Đằng", quote),
        "event_type": cited("MilitaryBattle", quote),
    }


def relation(head, kind, tail, quote="chỉ huy", **extra):
    payload = {
        "head_local_id": head,
        "relation_type": kind,
        "tail_local_id": tail,
        "quote": quote,
        "start": 0,
        "end": len(quote),
    }
    payload.update(extra)
    return payload


class ExtractSchemaTest(unittest.TestCase):
    def test_catalog_is_shared_with_ingest(self):
        self.assertIs(COMMON_PAIRS, RELATION_PAIRS)
        self.assertEqual(len(RELATION_PAIRS), 28)

    def test_commanded_is_accepted(self):
        result = parse_extraction({
            "entities": [person(), event()],
            "relations": [relation("p1", "COMMANDED", "e1")],
        })
        self.assertEqual(result.entities[0].entity_id, None)
        self.assertEqual(result.entities[0].verification_status.value, "DRAFT")
        self.assertEqual(result.relations[0].relation_type.value, "COMMANDED")

    def test_wrong_pair_is_rejected(self):
        place = {
            "local_id": "l1",
            "entity_type": "Place",
            "canonical_name": cited("Sông Bạch Đằng", "sông Bạch Đằng"),
        }
        with self.assertRaises(ValidationError):
            parse_extraction({
                "entities": [person(), place],
                "relations": [relation("p1", "TOOK_PLACE_AT", "l1", "sông Bạch Đằng")],
            })

    def test_family_role_is_required(self):
        child = person("p2", "Lê Nguyên Long")
        with self.assertRaises(ValidationError):
            parse_extraction({
                "entities": [person("p1", "Lê Lợi"), child],
                "relations": [relation("p1", "FAMILY_RELATION", "p2", "là cha")],
            })
        result = parse_extraction({
            "entities": [person("p1", "Lê Lợi"), child],
            "relations": [relation("p1", "FAMILY_RELATION", "p2", "là cha", role="FATHER")],
        })
        self.assertEqual(result.relations[0].role.value, "FATHER")

    def test_role_and_title_stay_on_their_relations(self):
        group = {
            "local_id": "g1",
            "entity_type": "Group",
            "canonical_name": cited("nhà Lê sơ", "nhà Lê"),
        }
        with self.assertRaises(ValidationError):
            parse_extraction({
                "entities": [person(), event()],
                "relations": [relation("p1", "COMMANDED", "e1", role="FATHER")],
            })
        with self.assertRaises(ValidationError):
            parse_extraction({
                "entities": [person(), event()],
                "relations": [relation("p1", "COMMANDED", "e1", title="Tiết chế")],
            })
        result = parse_extraction({
            "entities": [person(), group],
            "relations": [relation(
                "p1", "SERVED_IN", "g1", "làm quan",
                title="Hàn lâm viện thừa chỉ",
                official_rank="Quan văn",
            )],
        })
        self.assertEqual(result.relations[0].title, "Hàn lâm viện thừa chỉ")

    def test_four_new_relations(self):
        place = {
            "local_id": "l1",
            "entity_type": "Place",
            "canonical_name": cited("Hoa Lư", "Hoa Lư"),
        }
        group = {
            "local_id": "g1",
            "entity_type": "Group",
            "canonical_name": cited("nhà Lý", "nhà Lý"),
        }
        result = parse_extraction({
            "entities": [person("p1", "Lý Công Uẩn"), person("p2", "Lý Thái Tông"), place, group],
            "relations": [
                relation("p1", "RESIDED_AT", "l1", "người ở", place_role="HOMETOWN"),
                relation("p1", "GOVERNED", "l1", "làm quan", title="Chỉ huy sứ"),
                relation("p2", "SUCCEEDED", "p1", "nối ngôi"),
                relation("p1", "MEMBER_OF", "g1", "nhà Lý"),
            ],
        })
        self.assertEqual(result.relations[0].place_role.value, "HOMETOWN")
        self.assertEqual(result.relations[1].title, "Chỉ huy sứ")
        with self.assertRaises(ValidationError):
            parse_extraction({
                "entities": [person(), place],
                "relations": [relation("p1", "RESIDED_AT", "l1", "người ở")],
            })
        with self.assertRaises(ValidationError):
            parse_extraction({
                "entities": [person(), place],
                "relations": [relation("p1", "GOVERNED", "l1", "làm quan", place_role="RESIDENCE")],
            })
        with self.assertRaises(ValidationError):
            parse_extraction({
                "entities": [person(), group],
                "relations": [relation("p1", "RESIDED_AT", "g1", "người ở", place_role="RESIDENCE")],
            })

    def test_closed_catalog_and_unknown_field(self):
        bad = event()
        bad["event_type"] = cited("battle", "trận Bạch Đằng")
        with self.assertRaises(ValidationError):
            parse_extraction({"entities": [bad], "relations": []})
        extra = person()
        extra["needs_review"] = True
        with self.assertRaises(ValidationError):
            parse_extraction({"entities": [extra], "relations": []})

    def test_local_id_and_duplicate_edge(self):
        with self.assertRaises(ValidationError):
            parse_extraction({
                "entities": [person("p1"), person("p1", "Người khác")],
                "relations": [],
            })
        with self.assertRaises(ValidationError):
            parse_extraction({
                "entities": [person(), event()],
                "relations": [relation("p1", "COMMANDED", "missing")],
            })
        with self.assertRaises(ValidationError):
            parse_extraction({
                "entities": [person(), event()],
                "relations": [
                    relation("p1", "COMMANDED", "e1"),
                    relation("p1", "COMMANDED", "e1"),
                ],
            })

    def test_span_must_match_quote(self):
        bad = person()
        bad["canonical_name"] = {"value": "Trần Quốc Tuấn", "quote": "Tuấn", "start": 0, "end": 1}
        with self.assertRaises(ValidationError):
            parse_extraction({"entities": [bad], "relations": []})

    def test_measurement_si_pair_and_opaque_id(self):
        battle = event()
        battle["measurements"] = [{
            "raw_expression": "3 vạn quân",
            "quantity_raw": 3,
            "unit_raw": "vạn",
            "target_type": "TROOP_SIZE",
            "normalized_value_si": 30000,
            "si_unit": "person",
            "conversion_note": "1 vạn = 10000",
            "quote": "3 vạn quân",
            "start": 0,
            "end": len("3 vạn quân"),
        }]
        battle["entity_id"] = "EV00001"
        result = parse_extraction({"entities": [battle], "relations": []})
        self.assertEqual(result.entities[0].entity_id, "EV00001")
        broken = event()
        broken["measurements"] = [{
            "raw_expression": "3 vạn quân",
            "normalized_value_si": 30000,
            "quote": "3 vạn quân",
            "start": 0,
            "end": len("3 vạn quân"),
        }]
        with self.assertRaises(ValidationError):
            parse_extraction({"entities": [broken], "relations": []})
        wrong_id = person()
        wrong_id["entity_id"] = "EV00001"
        with self.assertRaises(ValidationError):
            parse_extraction({"entities": [wrong_id], "relations": []})

    def test_timespan_checks_calendar_fields(self):
        quote = "năm Mậu Tý"
        span = {
            "local_id": "t1",
            "entity_type": "TimeSpan",
            "canonical_name": cited("Năm Mậu Tý", quote),
            "lunar_year_ganzhi": cited("Mậu Tý", quote),
            "era_id": cited("ERA0001", quote),
            "era_year": cited(4, quote),
            "lunar_month": cited(3, quote),
        }
        result = parse_extraction({"entities": [span], "relations": []})
        self.assertEqual(result.entities[0].era_year.value, 4)
        span["era_id"] = cited("Trọng Hưng", quote)
        with self.assertRaises(ValidationError):
            parse_extraction({"entities": [span], "relations": []})
        span["era_id"] = cited("ERA0001", quote)
        span["lunar_month"] = cited(13, quote)
        with self.assertRaises(ValidationError):
            parse_extraction({"entities": [span], "relations": []})

    def test_influenced_by_accepts_event_and_rejects_person(self):
        concept = {
            "local_id": "c1",
            "entity_type": "Concept",
            "canonical_name": cited("nhân nghĩa", "nhân nghĩa"),
        }
        result = parse_extraction({
            "entities": [event(), concept],
            "relations": [relation("e1", "INFLUENCED_BY", "c1", "nhân nghĩa")],
        })
        self.assertEqual(result.relations[0].relation_type.value, "INFLUENCED_BY")
        with self.assertRaises(ValidationError):
            parse_extraction({
                "entities": [person(), concept],
                "relations": [relation("p1", "INFLUENCED_BY", "c1", "nhân nghĩa")],
            })


if __name__ == "__main__":
    unittest.main()
