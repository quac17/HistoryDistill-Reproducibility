# -*- coding: utf-8 -*-
from __future__ import annotations

import unittest
from decimal import Decimal

from pipeline.normalize import (
    load_catalogs,
    normalize_measurements,
    normalize_passage,
    normalize_time_spans,
)


class NormalizeTest(unittest.TestCase):
    def setUp(self) -> None:
        load_catalogs.cache_clear()

    def test_era_trong_hung_year_four(self) -> None:
        text = "Mậu Tý, niên hiệu Trọng Hưng thứ 4."
        spans = normalize_time_spans(text)
        eras = [item for item in spans if item["kind"] == "era"]
        self.assertEqual(len(eras), 1)
        self.assertEqual(eras[0]["era_id"], "ERA0001")
        self.assertEqual(eras[0]["solar_year_start"], 1288)
        self.assertEqual(eras[0]["status"], "resolved")

    def test_duplicate_era_name_ambiguous(self) -> None:
        # Thuận Thiên có ở Lý (1010–1028) và Lê sơ (1428–1433); thứ 1 khớp cả hai.
        spans = normalize_time_spans("niên hiệu Thuận Thiên thứ 1.")
        eras = [item for item in spans if item["kind"] == "era"]
        self.assertEqual(len(eras), 1)
        self.assertEqual(eras[0]["status"], "FLAGGED")
        self.assertIsNone(eras[0]["solar_year_start"])
        self.assertIsNone(eras[0]["era_id"])

    def test_long_era_name_resolved(self) -> None:
        spans = normalize_time_spans("niên hiệu Càn Phù Hữu Đạo thứ 1.")
        eras = [item for item in spans if item["kind"] == "era"]
        self.assertEqual(len(eras), 1)
        self.assertEqual(eras[0]["status"], "resolved")
        self.assertEqual(eras[0]["solar_year_start"], 1039)
        self.assertEqual(eras[0]["era_name"], "Càn Phù Hữu Đạo")

    def test_ganzhi_resolved(self) -> None:
        spans = normalize_time_spans("Năm Mậu Tý quân Nguyên hội ở sông Bạch Đằng.")
        ganzhi = [item for item in spans if item["kind"] == "ganzhi"]
        self.assertEqual(len(ganzhi), 1)
        self.assertEqual(ganzhi[0]["lunar_year_ganzhi"], "Mậu Tý")
        self.assertEqual(ganzhi[0]["status"], "resolved")

    def test_unknown_era_flagged(self) -> None:
        spans = normalize_time_spans("niên hiệu Ảo Danh thứ 1.")
        eras = [item for item in spans if item["kind"] == "era"]
        self.assertEqual(len(eras), 1)
        self.assertEqual(eras[0]["status"], "FLAGGED")
        self.assertIsNone(eras[0]["solar_year_start"])
        self.assertIsNone(eras[0]["era_id"])
        self.assertIn("Ảo Danh", eras[0]["raw_text"])

    def test_era_year_out_of_range_flagged(self) -> None:
        # Trọng Hưng 1285–1293; thứ 12 → 1296 vượt khoảng
        spans = normalize_time_spans("niên hiệu Trọng Hưng thứ 12.")
        eras = [item for item in spans if item["kind"] == "era"]
        self.assertEqual(len(eras), 1)
        self.assertEqual(eras[0]["era_id"], "ERA0001")
        self.assertEqual(eras[0]["status"], "FLAGGED")
        self.assertIsNone(eras[0]["solar_year_start"])

    def test_van_quan_to_si(self) -> None:
        hits = normalize_measurements("quân Nguyên khoảng 3 vạn quân.")
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["normalized_value_si"], Decimal("30000"))
        self.assertEqual(hits[0]["si_unit"], "person")
        self.assertEqual(hits[0]["status"], "resolved")

    def test_hoc_leaves_si_empty(self) -> None:
        hits = normalize_measurements("cấp 50 hộc lương.")
        self.assertEqual(len(hits), 1)
        self.assertIsNone(hits[0]["normalized_value_si"])
        self.assertEqual(hits[0]["status"], "FLAGGED")

    def test_van_without_troop_context_flagged(self) -> None:
        hits = normalize_measurements("khoảng 3 vạn thóc trong kho.")
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["unit_raw"], "vạn")
        self.assertIsNone(hits[0]["normalized_value_si"])
        self.assertEqual(hits[0]["status"], "FLAGGED")

    def test_passage_combines(self) -> None:
        body = normalize_passage(
            "Năm Mậu Tý, niên hiệu Trọng Hưng thứ 4, khoảng 3 vạn quân."
        )
        self.assertGreaterEqual(len(body["time_spans"]), 2)
        self.assertEqual(len(body["measurements"]), 1)


if __name__ == "__main__":
    unittest.main()
