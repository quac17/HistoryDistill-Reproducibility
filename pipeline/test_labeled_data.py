# -*- coding: utf-8 -*-
"""Kiểm ca nhãn, chia train / eval / test, chuyển ca sang JSON trích xuất."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from eval.runner import run_q1
from pipeline.labeled_data import (
    case_checksum,
    check_case,
    check_chunk_text,
    load_jsonl,
    split_cases,
    split_counts,
    to_extraction,
    write_jsonl,
)
from schema.extract import ExtractionResult

ROOT = Path(__file__).resolve().parents[1]
INGEST = ROOT / "data" / "ingest" / "toan-thu-thanh-tong.jsonl"

TEXT = "Hoảng, con trưởng dòng đích của Thái Tông."


def case(case_id: str = "c1", **extra) -> dict:
    return {
        "case_id": case_id,
        "text": TEXT,
        "entities": [
            {"local_id": "p1", "entity_type": "Person", "canonical_name": "Hoảng", "start": 0, "end": 5},
            {"local_id": "p2", "entity_type": "Person", "canonical_name": "Thái Tông", "start": 32, "end": 41},
        ],
        "relations": [{
            "head_local_id": "p1", "relation_type": "FAMILY_RELATION", "tail_local_id": "p2",
            "quote": TEXT[:41], "start": 0, "end": 41, "role": "CHILD",
        }],
        **extra,
    }


class CheckTest(unittest.TestCase):
    def test_valid_case_passes_gold_and_extract_schema(self):
        self.assertEqual(check_case(case(draft=True, chunk_id="chunk_0001")), [])
        result = ExtractionResult.model_validate(to_extraction(case()))
        self.assertEqual(result.entities[0].verification_status.value, "DRAFT")
        self.assertIsNone(result.entities[0].entity_id)

    def test_name_off_position_is_rejected(self):
        bad = case()
        bad["entities"][1]["start"] = 31
        self.assertTrue(any("tên lệch" in error for error in check_case(bad)))

    def test_family_relation_without_role_is_rejected(self):
        bad = case()
        del bad["relations"][0]["role"]
        self.assertTrue(check_case(bad))

    def test_checksum_ignores_source_fields(self):
        self.assertEqual(case_checksum(case()), case_checksum(case(draft=True, source_title="X")))

    def test_chunk_text_must_match(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "src").mkdir()
            (root / "src" / "chunks.json").write_text(
                json.dumps({"chunks": [{"chunk_id": "chunk_0001", "text": TEXT}]}), encoding="utf-8")
            self.assertIsNone(check_chunk_text(case(source_dir="src", chunk_id="chunk_0001"), root))
            other = case(source_dir="src", chunk_id="chunk_0001")
            other["text"] = TEXT + " "
            self.assertIn("khác chữ", check_chunk_text(other, root))


class SplitTest(unittest.TestCase):
    def test_counts(self):
        self.assertEqual(split_counts(20), {"train": 14, "eval": 3, "test": 3})
        self.assertEqual(split_counts(8), {"train": 6, "eval": 1, "test": 1})
        self.assertEqual(split_counts(2), {"train": 2, "eval": 0, "test": 0})

    def test_split_is_deterministic_and_each_case_once(self):
        cases = [case("a%02d" % index, origin="dev.jsonl") for index in range(20)]
        cases += [case("d%02d" % index, origin="draft.jsonl", draft=True) for index in range(8)]
        first = split_cases(cases)
        second = split_cases(list(reversed(cases)))
        self.assertEqual(first, second)
        ids = [item["case_id"] for name in first for item in first[name]]
        self.assertEqual(sorted(ids), sorted(item["case_id"] for item in cases))
        for name in ("eval", "test"):
            self.assertTrue(any(item.get("draft") for item in first[name]))

    def test_stratified_split_prevents_zero_shot_relations(self):
        cases = [case("a%02d" % index, origin="dev.jsonl") for index in range(17)]
        for idx, rtype in enumerate(("RULED", "RULED", "RULED")):
            c = {
                "case_id": f"rare_{idx}",
                "origin": "dev.jsonl",
                "text": "Đinh Bộ Lĩnh lập ra nhà Đinh.",
                "entities": [
                    {"local_id": "p1", "entity_type": "Person", "canonical_name": "Đinh Bộ Lĩnh", "start": 0, "end": 12},
                    {"local_id": "g1", "entity_type": "Group", "canonical_name": "nhà Đinh", "start": 20, "end": 28},
                ],
                "relations": [
                    {
                        "head_local_id": "p1",
                        "relation_type": rtype,
                        "tail_local_id": "g1",
                        "quote": "Đinh Bộ Lĩnh lập ra nhà Đinh",
                        "start": 0,
                        "end": 28,
                    }
                ],
            }
            cases.append(c)
        splits = split_cases(cases)
        train_rels = {r["relation_type"] for item in splits["train"] for r in item.get("relations", [])}
        eval_rels = {r["relation_type"] for item in splits["eval"] for r in item.get("relations", [])}
        test_rels = {r["relation_type"] for item in splits["test"] for r in item.get("relations", [])}
        self.assertIn("RULED", train_rels)
        self.assertIn("RULED", eval_rels)
        self.assertIn("RULED", test_rels)

    def test_runner_reads_split_with_source_fields(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_jsonl(root / "extract" / "eval.jsonl", [case(draft=True, origin="x", chunk_id="c")])
            summary = run_q1("eval", root=root)
            self.assertEqual(summary["draft_cases"], 1)


class IngestFolderTest(unittest.TestCase):
    def test_ingest_file_matches_source_chunks(self):
        if not INGEST.is_file():
            self.skipTest("chưa có file nạp")
        for row in load_jsonl(INGEST):
            self.assertEqual(check_case(row), [], row["case_id"])
            self.assertIsNone(check_chunk_text(row, ROOT), row["case_id"])
            self.assertTrue(row["source_title"])


if __name__ == "__main__":
    unittest.main()
