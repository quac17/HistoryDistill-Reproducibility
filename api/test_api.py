# -*- coding: utf-8 -*-
"""Kiểm DTO và các route khung."""
from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from api.main import app


def cited(value: str, quote: str = "abc") -> dict:
    return {"value": value, "quote": quote, "start": 0, "end": len(quote)}


class ApiTest(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)

    def test_extract_rejects_unknown_field(self) -> None:
        response = self.client.post("/extract-5w1h", json={"text": "một đoạn", "entity_id": "P00001"})
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["code"], "schema")

    def test_extract_returns_entities_with_mock_llm(self) -> None:
        old = os.environ.get("EXTRACT_LLM_MODE")
        os.environ["EXTRACT_LLM_MODE"] = "mock"
        try:
            response = self.client.post("/extract-5w1h", json={
                "text": "Trần Quốc Tuấn chỉ huy trận Bạch Đằng.",
            })
        finally:
            if old is None:
                os.environ.pop("EXTRACT_LLM_MODE", None)
            else:
                os.environ["EXTRACT_LLM_MODE"] = old
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertGreaterEqual(len(body["entities"]), 1)
        self.assertIn("routing", body)
        self.assertIn(body["verification_status"], ("DRAFT", "FLAGGED", "VERIFIED"))
        for entity in body["entities"]:
            self.assertIsNone(entity.get("entity_id"))

    def test_chunks_splits_a_short_passage(self) -> None:
        response = self.client.post("/chunks", json={
            "text": "Trần Quốc Tuấn cầm quân. Ông cho quân giả thua.",
            "source_title": "Sử ký",
        })
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(len(body["chunks"]), 1)
        chunk = body["chunks"][0]
        self.assertEqual(chunk["chunk_id"], "chunk_0001")
        self.assertEqual(chunk["source_title"], "Sử ký")
        self.assertTrue(any(hit["status"] == "resolved" for hit in chunk["pronouns"]))

    def test_ingest_allows_empty_entity_id(self) -> None:
        minted = {"entity_count": 1, "relation_count": 0, "entity_ids": {"p1": "P00001"}, "run_id": None}
        with patch("api.routes.require_databases"), \
                patch("api.routes.ingest_extraction", return_value=minted) as ingest:
            response = self.client.post("/ingest-graph", json={
                "entities": [{
                    "local_id": "p1",
                    "entity_type": "Person",
                    "canonical_name": cited("Trần Quốc Tuấn"),
                }],
                "relations": [],
            })
        self.assertEqual(response.status_code, 200)
        self.assertIsNone(ingest.call_args.args[0].entities[0].entity_id)
        body = response.json()
        self.assertEqual(body["entity_count"], 1)
        self.assertIn("p1", body["entity_ids"])

    def test_normalize_era_and_troops(self) -> None:
        response = self.client.post("/normalize", json={
            "text": "Năm Mậu Tý, niên hiệu Trọng Hưng thứ 4, khoảng 3 vạn quân.",
        })
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertTrue(any(item.get("era_id") == "ERA0001" for item in body["time_spans"]))
        self.assertEqual(body["measurements"][0]["normalized_value_si"], 30000)
        self.assertNotIn("entity_id", body)
        dumped = str(body)
        self.assertNotRegex(dumped, r"\b(?:TIM|P|EV)\d{4,5}\b")

    def test_normalize_rejects_missing_text(self) -> None:
        response = self.client.post("/normalize", json={})
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["code"], "schema")

    def test_eval_extract_smoke(self) -> None:
        text = "Hưng Đạo Vương chỉ huy trận trên sông Bạch Đằng"
        response = self.client.post("/eval/extract", json={
            "gold": {
                "case_id": "api_smoke",
                "text": text,
                "entities": [{
                    "entity_type": "Person",
                    "canonical_name": "Hưng Đạo Vương",
                    "start": 0,
                    "end": 14,
                    "local_id": "p1",
                }],
                "relations": [],
            },
            "prediction": {
                "entities": [{
                    "local_id": "p1",
                    "entity_type": "Person",
                    "canonical_name": {
                        "value": "Hưng Đạo Vương",
                        "quote": "Hưng Đạo Vương",
                        "start": 0,
                        "end": 14,
                    },
                }],
                "relations": [],
            },
        })
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["ner_strict"]["f1"], 1.0)

    def test_ingest_rejects_bad_entity_id(self) -> None:
        response = self.client.post("/ingest-graph", json={
            "entities": [{
                "local_id": "p1",
                "entity_id": "BAD",
                "entity_type": "Person",
                "canonical_name": cited("Trần Quốc Tuấn"),
            }],
            "relations": [],
        })
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["code"], "schema")


if __name__ == "__main__":
    unittest.main()
