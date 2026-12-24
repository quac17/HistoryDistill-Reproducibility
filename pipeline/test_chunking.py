# -*- coding: utf-8 -*-
"""Kiểm tách đoạn và giải đại từ."""
from __future__ import annotations

import unittest

from pipeline.chunking import (
    build_llm_prompt_blocks,
    build_phobert_context_header,
    sentence_spans,
    split_document,
)
from pipeline.pronouns import resolve_document_pronouns, resolve_pronouns


def words(count: int, token: str = "chữ") -> str:
    return " ".join("%s%d." % (token, index) for index in range(count))


class ChunkTest(unittest.TestCase):
    def test_heading_and_short_paragraph_merge_forward(self):
        text = "# Mục dài\n\n" + words(12, "Trận") + "\n\nGhi chú ngắn.\n\n# Mục sau\n\n" + words(12, "Việc")
        chunks = split_document(text, "Sử ký", min_words=10, max_words=800)
        extract = [chunk for chunk in chunks if chunk["role"] != "child"]
        self.assertEqual(len(extract), 2)
        self.assertEqual(extract[0]["source_title"], "Sử ký")
        self.assertEqual(extract[0]["chunk_id"], "chunk_0001")
        self.assertIn("Ghi chú ngắn.", extract[0]["text"])
        self.assertNotIn("Ghi chú ngắn.", extract[1]["text"])
        self.assertIn("Mục sau", extract[1]["text"])
        self.assertNotIn("1288", extract[0]["chunk_id"])

    def test_temporal_cut_waits_for_minimum_length(self):
        text = "Trần Quốc Tuấn ra quân. Năm sau quân về."
        chunks = split_document(text, "Sử ký", min_words=10, max_words=800)
        self.assertEqual(len(chunks), 1)
        long_text = words(12, "Câu") + " Năm sau quân về kinh."
        chunks = split_document(long_text, "Sử ký", min_words=10, max_words=800)
        self.assertEqual(len(chunks), 2)
        self.assertTrue(chunks[1]["overlap_prefix"])

    def test_long_chunk_gets_children(self):
        text = words(850, "Câu")
        chunks = split_document(text, "Sử ký")
        roles = [chunk["role"] for chunk in chunks]
        self.assertEqual(roles[0], "parent")
        self.assertIn("child", roles)
        self.assertTrue(all(chunk["parent_chunk_id"] == "chunk_0001" for chunk in chunks if chunk["role"] == "child"))

    def test_sentence_does_not_break_inside_parentheses(self):
        spans = sentence_spans("Đặt Tượng quận (Nay là đất Quảng Tây. Xem Tb 3, 20). Năm sau quân về.")
        self.assertEqual(len(spans), 2)
        self.assertTrue(spans[0][1].endswith("20)."))
        self.assertEqual(spans[1][0], spans[0][1].__len__() + 1)

    def test_year_heading_attaches_forward_and_years_do_not_merge(self):
        text = (
            "## Năm Giáp Thìn (267 tr.c.ng.).\n\n### Thục Vương lấy nước.\n" + words(15, "Việc")
            + "\n\n## Năm Bính Ngọ (255 tr.c.ng.).\n\n### Đắp Loa thành.\n" + words(15, "Thành")
        )
        chunks = split_document(text, "Cương mục", min_words=40, max_words=800)
        self.assertEqual(len(chunks), 2)
        self.assertTrue(chunks[0]["text"].startswith("## Năm Giáp Thìn"))
        self.assertIn("### Thục Vương lấy nước.", chunks[0]["text"])
        self.assertNotIn("Bính Ngọ", chunks[0]["text"])
        self.assertTrue(chunks[1]["text"].startswith("## Năm Bính Ngọ"))
        self.assertEqual(chunks[0]["time_context"], "")

    def test_year_with_only_a_heading_stays_alone(self):
        text = (
            "## Năm Đinh Tị (124 tr.c.ng.).\n\n### Nhà Triệu dùng Lữ Gia làm thái phó.\n\n"
            "## Năm Mậu Ngọ (123 tr.c.ng.).\n\n### Lập hoàng hậu.\n" + words(15, "Việc")
        )
        chunks = split_document(text, "Cương mục", min_words=40, max_words=800)
        self.assertEqual(len(chunks), 2)
        self.assertNotIn("Mậu Ngọ", chunks[0]["text"])

    def test_cut_inside_a_year_keeps_time_context(self):
        text = "## Năm Nhâm Tất (179 tr.c.ng.).\n\n### Nhà Hán sai Lục Giả.\n" + words(15, "Câu") + " Bấy giờ vương hạ lệnh."
        chunks = split_document(text, "Cương mục", min_words=10, max_words=800)
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0]["time_context"], "")
        self.assertEqual(chunks[1]["time_context"], "Năm Nhâm Tất (179 tr.c.ng.).")


class PronounTest(unittest.TestCase):
    def test_pronoun_links_to_the_previous_name(self):
        hits = resolve_pronouns("Trần Quốc Tuấn cầm quân. Ông cho quân giả thua.")
        self.assertEqual(hits[0]["status"], "resolved")
        self.assertEqual(hits[0]["antecedent"], "Trần Quốc Tuấn")
        self.assertNotIn("entity_id", hits[0])

    def test_two_names_and_missing_antecedent_are_flagged(self):
        hits = resolve_pronouns("Lê Lợi và Nguyễn Trãi ngồi bàn. Ông cầm bút.")
        self.assertEqual(hits[0]["status"], "FLAGGED")
        bare = resolve_pronouns("Quân kéo ra sông. Ngài đứng trên bờ.")
        self.assertEqual(bare[0]["status"], "FLAGGED")

    def test_place_time_and_title(self):
        text = "Trận diễn ra tại sông Bạch Đằng. Tại đây quân cắm cọc."
        place = resolve_pronouns(text)[0]
        self.assertEqual(place["kind"], "place")
        self.assertEqual(place["status"], "resolved")
        self.assertIn("Bạch Đằng", place["antecedent"])
        timed = resolve_pronouns("Năm Mậu Tý, niên hiệu Trọng Hưng thứ 4. Bấy giờ thủy triều rút.")
        self.assertEqual(timed[0]["kind"], "time")
        self.assertEqual(timed[0]["status"], "resolved")
        title = resolve_pronouns("Trần Quốc Tuấn thắng trận. Bệ hạ nghe tin.")
        self.assertEqual(title[0]["kind"], "title")
        self.assertEqual(title[0]["status"], "FLAGGED")

    def test_standoff_context_envelope_is_non_destructive_and_preserves_offsets(self):
        text = (
            "# Nhà Trần\n\n"
            "## Năm Mậu Tý (1288)\n\n"
            "### Trận Bạch Đằng\n"
            "Hưng Đạo Đại Vương Trần Quốc Tuấn thống lĩnh quân dân nhà Trần chống quân Nguyên. "
            "Nước thủy triều đang lên cao trên cửa sông. "
            "Năm 1288, Đại vương sai người đóng cọc gỗ. Ông hạ lệnh nhử địch vào bãi cọc."
        )
        chunks = split_document(text, "Đại Việt sử ký toàn thư", min_words=10, max_words=200)
        self.assertEqual(len(chunks), 2)
        # Không nối overlap vào text gốc của chunk 2 -> offset sạch, không trùng lặp văn bản
        self.assertTrue(chunks[1]["text"].startswith("Năm 1288, Đại vương"))
        self.assertIn("Nước thủy triều đang lên cao", chunks[1]["context_envelope"]["prev_tail_sentences"][-1])
        # Cây đề mục phân cấp H1 -> H2 -> H3 được bảo toàn
        self.assertEqual(
            chunks[1]["context_envelope"]["section_path"],
            ["Nhà Trần", "Năm Mậu Tý (1288)", "Trận Bạch Đằng"],
        )
        # Tự động tra vua đương triều năm 1288 từ init_reference.json (Trần Nhân Tông)
        self.assertEqual(chunks[1]["context_envelope"]["time_context"]["solar_year"], 1288)
        self.assertEqual(chunks[1]["context_envelope"]["time_context"]["reigning_monarch"], "Trần Nhân Tông")

        resolve_document_pronouns(chunks)
        # Chunk 1: TITLE_ATTACHED_GUARD không đánh cờ FLAGGED cho "Đại Vương" trong "Hưng Đạo Đại Vương Trần Quốc Tuấn"
        self.assertEqual([h for h in chunks[0]["pronouns"] if h["status"] == "FLAGGED"], [])
        # Chunk 2: "Đại vương" xuyên đoạn được giải sang "Trần Quốc Tuấn" qua carried_title_match, "Ông" qua cross_chunk/salience
        hit_map = {h["surface"]: h for h in chunks[1]["pronouns"]}
        self.assertEqual(hit_map["Đại vương"]["status"], "resolved")
        self.assertEqual(hit_map["Đại vương"]["antecedent"], "Trần Quốc Tuấn")
        self.assertEqual(hit_map["Đại vương"]["resolution_rule"], "carried_title_match")
        # Kiểm tra helper cho PhoBERT Fast Path và AI Verify Path
        ctx_header = build_phobert_context_header(chunks[1])
        self.assertIn("[CTX]", ctx_header)
        self.assertIn("1288", ctx_header)
        llm_blocks = build_llm_prompt_blocks(chunks[1])
        self.assertEqual(llm_blocks["target_text"], chunks[1]["text"])
        self.assertTrue(llm_blocks["read_only_context"]["prev_tail_sentences"])

    def test_salience_window_bridges_intermediate_sentence_and_title_guard(self):
        # Câu giữa không có tên riêng -> Salience Window W=3 vẫn giữ "Trần Quốc Tuấn" cho câu 3
        text = "Vua Trần Nhân Tông cử Trần Quốc Tuấn cầm quân. Gió bắc thổi mạnh trên sông. Ông hạ lệnh tiến công."
        hits = resolve_pronouns(text)
        # "Vua" đứng liền trước "Trần Nhân Tông" nên KHÔNG bị đánh FLAGGED bởi TITLE_ATTACHED_GUARD
        self.assertFalse(any(h["surface"] == "Vua" for h in hits))
        ong_hit = next(h for h in hits if h["surface"] == "Ông")
        # Có 2 tên (Trần Nhân Tông, Trần Quốc Tuấn) ở câu 1 nên vẫn cẩn trọng FLAGGED (không đoán bừa)
        self.assertEqual(ong_hit["status"], "FLAGGED")

        single_text = "Trần Quốc Tuấn dựng trận địa trên sông. Nước triều rút nhanh xuống biển. Ông hạ lệnh phản công."
        single_hits = resolve_pronouns(single_text)
        self.assertEqual(single_hits[0]["status"], "resolved")
        self.assertEqual(single_hits[0]["antecedent"], "Trần Quốc Tuấn")
        self.assertEqual(single_hits[0]["resolution_rule"], "salience_window_unique")

    def test_era_monarch_lookup_resolves_standalone_king_title(self):
        env = {
            "section_path": ["Nhà Trần", "Năm Mậu Tý (1288)"],
            "time_context": {"raw": "Năm 1288", "solar_year": 1288, "reigning_monarch": "Trần Nhân Tông"},
            "prev_tail_sentences": [],
            "carried_salient_entities": [],
        }
        hits = resolve_pronouns("Nhà vua ngự giá thân chinh.", context_envelope=env)
        vua_hits = [h for h in hits if h["kind"] == "title"]
        self.assertEqual(len(vua_hits), 1)
        self.assertEqual(vua_hits[0]["status"], "resolved")
        self.assertEqual(vua_hits[0]["antecedent"], "Trần Nhân Tông")
        self.assertEqual(vua_hits[0]["resolution_rule"], "era_monarch_lookup")


if __name__ == "__main__":
    unittest.main()
