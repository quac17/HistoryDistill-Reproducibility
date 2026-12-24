# -*- coding: utf-8 -*-
"""Unit tests cho Luồng 2 (F2_ver1): Query Parser, Entity Linking + G5 Veto, Hybrid Retrieval & Dual-Axis V2."""
from __future__ import annotations

import unittest

from api.dto import Flow2QueryRequest, Flow2QueryResponse
from pipeline.query_parser import generate_taboo_variants, is_taboo_tontong_pair, parse_query
from services.flow2_retrieval import (
    Flow2RetrievalEngine,
    PortableKnowledgeStore,
    compute_source_priority,
    lookup_source_meta,
)


def _build_mini_store() -> PortableKnowledgeStore:
    store = PortableKnowledgeStore()
    # Static-like curated entities
    store._upsert_entity(
        "Person",
        "Trần Quốc Tuấn",
        entity_id="P00001",
        aliases=["Trần Quốc Tuấn", "Hưng Đạo Đại Vương", "Hưng Đạo Vương"],
        start_year=1228,
        end_year=1300,
        is_static_kb=True,
    )
    store._upsert_entity(
        "Person",
        "Trần Thái Tông",
        entity_id="P00003",
        aliases=["Trần Thái Tông", "Thái Tông", "Trần Cảnh"],
        start_year=1218,
        end_year=1277,
        is_static_kb=True,
    )
    store._upsert_entity(
        "Person",
        "Trần Thánh Tông",
        entity_id="P00004",
        aliases=["Trần Thánh Tông", "Thánh Tông"],
        start_year=1240,
        end_year=1290,
        is_static_kb=True,
    )
    store._upsert_entity(
        "Person",
        "Trần Nhân Tông",
        entity_id="P00005",
        aliases=["Trần Nhân Tông", "Thượng hoàng Trần Nhân Tông"],
        start_year=1258,
        end_year=1308,
        is_static_kb=True,
    )
    store._upsert_entity(
        "Person",
        "Lý Thái Tông",
        entity_id="P00006",
        aliases=["Lý Thái Tông", "Thái Tông"],
        start_year=1000,
        end_year=1054,
        is_static_kb=True,
    )
    store._upsert_entity(
        "Event",
        "Trận Bạch Đằng (938)",
        entity_id="EV00001",
        aliases=["Trận Bạch Đằng (938)", "Trận Bạch Đằng", "Trận Bạch Đằng 938", "Trận Bạch Đằng năm 938"],
        start_year=938,
        end_year=938,
        is_static_kb=True,
    )
    store._upsert_entity(
        "Event",
        "Trận Bạch Đằng (1288)",
        entity_id="EV00003",
        aliases=["Trận Bạch Đằng (1288)", "Trận Bạch Đằng", "Trận Bạch Đằng 1288", "Trận Bạch Đằng năm 1288"],
        start_year=1288,
        end_year=1288,
        is_static_kb=True,
    )
    store._upsert_entity(
        "Place",
        "Văn miếu Quốc Tử Giám",
        entity_id="LOC0005",
        aliases=["Văn miếu Quốc Tử Giám", "Văn miếu"],
        is_static_kb=True,
    )
    store._upsert_entity(
        "Group",
        "Nhà Lý",
        entity_id="GRP0001",
        aliases=["Nhà Lý", "Triều Lý"],
        start_year=1009,
        end_year=1225,
        is_static_kb=True,
    )
    store._upsert_entity(
        "Source",
        "Đại Việt sử ký toàn thư",
        entity_id="SRC0001",
        aliases=["Đại Việt sử ký toàn thư"],
        is_static_kb=True,
    )
    for rec in store.entities.values():
        for al in rec.aliases:
            from pipeline.query_parser import unaccent_text

            au = unaccent_text(al)
            if au and rec.entity_id not in store.exact_unaccent_idx[au]:
                store.exact_unaccent_idx[au].append(rec.entity_id)

    # Chunk 1: SGK 7 - Bạch Đằng 1288 + Trần Quốc Tuấn
    store.add_chunk_record(
        chunk_id="c_sgk7_1288",
        text="Năm 1288, Hưng Đạo Đại Vương Trần Quốc Tuấn chỉ huy quân dân nhà Trần đại thắng quân Nguyên trong Trận Bạch Đằng năm 1288.",
        source_title="Sách giáo khoa Lịch sử và Địa lí 7",
        entities=[
            {"local_id": "e1", "canonical_name": "Trần Quốc Tuấn", "entity_type": "Person"},
            {"local_id": "e2", "canonical_name": "Trận Bạch Đằng năm 1288", "entity_type": "Event"},
        ],
        relations=[
            {"head_local_id": "e1", "relation_type": "COMMANDED", "tail_local_id": "e2", "quote": "Trần Quốc Tuấn chỉ huy Trận Bạch Đằng năm 1288"}
        ],
        context_year=1288,
    )
    # Chunk 2: Toàn thư - Trần Quốc Tuấn + Trần Nhân Tông + Bạch Đằng 1288
    store.add_chunk_record(
        chunk_id="c_toanthu_1288",
        text="Năm 1288, Thượng hoàng Trần Thánh Tông và vua Trần Nhân Tông cùng Trần Quốc Tuấn đánh bại quân Nguyên tại Trận Bạch Đằng năm 1288.",
        source_title="Đại Việt sử ký toàn thư",
        entities=[
            {"local_id": "e1", "canonical_name": "Trần Quốc Tuấn", "entity_type": "Person"},
            {"local_id": "e2", "canonical_name": "Trần Nhân Tông", "entity_type": "Person"},
            {"local_id": "e3", "canonical_name": "Trần Thánh Tông", "entity_type": "Person"},
            {"local_id": "e4", "canonical_name": "Trận Bạch Đằng năm 1288", "entity_type": "Event"},
        ],
        relations=[
            {"head_local_id": "e1", "relation_type": "COMMANDED", "tail_local_id": "e4", "quote": "Trần Quốc Tuấn đánh bại quân Nguyên"}
        ],
        context_year=1288,
    )
    # Chunk 3: Cương mục - Trần Thái Tôn (dị bản kỵ húy)
    store.add_chunk_record(
        chunk_id="c_cuongmuc_thaiton",
        text="Trần Thái Tôn lên ngôi năm 1226, mở đầu triều Trần và trực tiếp chỉ huy cuộc kháng chiến năm 1258.",
        source_title="Khâm định Việt sử thông giám cương mục",
        entities=[
            {"local_id": "e1", "canonical_name": "Trần Thái Tông", "entity_type": "Person"},
        ],
        relations=[],
        context_year=1258,
    )
    # Chunk 4: Toàn thư - Lý Thái Tông + Nhà Lý + Văn miếu Quốc Tử Giám
    store.add_chunk_record(
        chunk_id="c_toanthu_ly",
        text="Lý Thái Tông trị vì thời Nhà Lý. Sau đó nhà Lý dựng Văn miếu Quốc Tử Giám tại Thăng Long. Trước đó Ngô Quyền thắng Trận Bạch Đằng năm 938.",
        source_title="Đại Việt sử ký toàn thư",
        entities=[
            {"local_id": "e1", "canonical_name": "Lý Thái Tông", "entity_type": "Person"},
            {"local_id": "e2", "canonical_name": "Nhà Lý", "entity_type": "Group"},
            {"local_id": "e3", "canonical_name": "Văn miếu Quốc Tử Giám", "entity_type": "Place"},
            {"local_id": "e4", "canonical_name": "Trận Bạch Đằng năm 938", "entity_type": "Event"},
            {"local_id": "e5", "canonical_name": "Đại Việt sử ký toàn thư", "entity_type": "Source"},
        ],
        relations=[],
        context_year=1050,
    )
    # Chunk 5: Folk-only - Việt điện u linh (Thần Long Đỗ)
    store.add_chunk_record(
        chunk_id="c_folk_longdo",
        text="Thần Long Đỗ hiện linh giúp Cao Biền khi đắp thành Đại La theo truyền thuyết dân gian.",
        source_title="Việt điện u linh tập",
        entities=[
            {"local_id": "e1", "canonical_name": "Thần Long Đỗ", "entity_type": "Person"},
        ],
        relations=[],
        context_year=866,
    )
    store.finalize_indexes()
    return store


class TestQueryParser(unittest.TestCase):
    def test_title_prefix_and_short_entity_classification(self) -> None:
        p = parse_query("thượng hoàng trần nhân tông")
        self.assertEqual(p.query_kind, "SHORT_ENTITY")
        self.assertEqual(p.core_unaccent, "tran nhan tong")
        self.assertIn("thượng hoàng", p.title_modifiers)

    def test_word_boundary_prevents_false_question_classification(self) -> None:
        for q in ("trần thái tôn", "hưng đạo đại vương", "thái tông", "trần thủ độ", "trần thái tônng"):
            p = parse_query(q)
            self.assertEqual(p.query_kind, "SHORT_ENTITY", msg=f"Failed for {q}")

    def test_natural_question_intent_and_year_extraction(self) -> None:
        p = parse_query("ai chỉ huy trận Bạch Đằng năm 1288?")
        self.assertEqual(p.query_kind, "NATURAL_QUESTION")
        self.assertEqual(p.years, (1288,))
        self.assertIn("COMMANDED", p.relation_intents)

    def test_taboo_variant_helpers(self) -> None:
        variants = generate_taboo_variants("Trần Thái Tông")
        self.assertIn("Trần Thái Tôn", variants)
        self.assertTrue(is_taboo_tontong_pair("Trần Thái Tôn", "Trần Thái Tông"))
        self.assertFalse(is_taboo_tontong_pair("Trần Thái Tông", "Trần Thánh Tông"))


class TestFlow2RetrievalEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.store = _build_mini_store()
        cls.engine = Flow2RetrievalEngine(cls.store)

    def test_taboo_variant_resolves_with_note(self) -> None:
        r = self.engine.query("Trần Thái Tôn", mode="ACADEMIC_RESEARCH")
        self.assertEqual(r["status"], "RESOLVED")
        self.assertEqual(r["matched_entities"][0]["entity_id"], "P00003")
        self.assertEqual(r["matched_entities"][0]["match_kind"], "TABOO_VARIANT")
        self.assertIsNotNone(r["matched_entities"][0]["match_note"])

    def test_homonyms_trigger_ambiguous_without_year(self) -> None:
        r_king = self.engine.query("Thái Tông")
        self.assertEqual(r_king["status"], "AMBIGUOUS")
        eids = {m["entity_id"] for m in r_king["matched_entities"]}
        self.assertEqual(eids, {"P00003", "P00006"})

        r_bd = self.engine.query("Trận Bạch Đằng")
        self.assertEqual(r_bd["status"], "AMBIGUOUS")
        self.assertEqual({m["entity_id"] for m in r_bd["matched_entities"]}, {"EV00001", "EV00003"})

    def test_year_disambiguates_homonymous_event(self) -> None:
        r = self.engine.query("Trận Bạch Đằng 1288")
        self.assertEqual(r["status"], "RESOLVED")
        self.assertEqual([m["entity_id"] for m in r["matched_entities"]], ["EV00003"])
        self.assertTrue(any(f["relation_type"] == "COMMANDED" for f in r["graph_facts"]))

    def test_g5_vetoes_block_place_dynasty_and_title_subset_traps(self) -> None:
        r_place = self.engine.query("Văn miếu Bắc Ninh")
        self.assertEqual(r_place["status"], "NOT_FOUND")
        self.assertEqual(r_place["matched_entities"], [])

        r_dyn = self.engine.query("Nhà Tiền Lý")
        self.assertEqual(r_dyn["status"], "NOT_FOUND")
        self.assertEqual(r_dyn["matched_entities"], [])

        r_src = self.engine.query("Đại Việt sử ký")
        self.assertNotIn("SRC0001", [m["entity_id"] for m in r_src["matched_entities"]])

    def test_typo_returns_suggestion_only_never_silent_swap(self) -> None:
        r = self.engine.query("Trần Thái Tônng")
        self.assertEqual(r["status"], "SUGGESTION_ONLY")
        self.assertEqual(r["matched_entities"], [])
        self.assertEqual(r["top_sources"], [])
        self.assertTrue(any(d["entity_id"] == "P00003" for d in r["did_you_mean"]))

    def test_dual_axis_mode_priority_and_folk_only_warning(self) -> None:
        sgk = lookup_source_meta("Sách giáo khoa Lịch sử và Địa lí 7")
        toanthu = lookup_source_meta("Đại Việt sử ký toàn thư")
        self.assertGreater(
            compute_source_priority(sgk, "STUDENT_EXAM_PREP"),
            compute_source_priority(toanthu, "STUDENT_EXAM_PREP"),
        )
        self.assertGreater(
            compute_source_priority(toanthu, "ACADEMIC_RESEARCH"),
            compute_source_priority(sgk, "ACADEMIC_RESEARCH"),
        )

        r_folk = self.engine.query("Thần Long Đỗ", mode="ACADEMIC_RESEARCH")
        self.assertEqual(r_folk["status"], "RESOLVED")
        self.assertIn("FOLK_ONLY_WARNING", r_folk["corroboration_flags"])
        self.assertEqual(r_folk["top_sources"][0]["book_title"], "Việt điện u linh tập")

        r_corr = self.engine.query("Trần Quốc Tuấn")
        self.assertIn("CORROBORATED_MULTI_SOURCE", r_corr["corroboration_flags"])

    def test_ablation_strategies_and_dto_schema(self) -> None:
        req = Flow2QueryRequest(query="ai chỉ huy trận Bạch Đằng năm 1288?", mode="STUDENT_EXAM_PREP")
        for strat in ("hybrid", "bm25_only", "graph_only"):
            res = self.engine.query(req.query, mode=req.mode, retrieval_strategy=strat)
            validated = Flow2QueryResponse.model_validate(res)
            self.assertEqual(validated.retrieval_strategy, strat)
            self.assertGreaterEqual(len(validated.top_sources), 1)

    def test_f2_ver2_dynasty_boundary_and_mode_flip(self) -> None:
        r_ly = self.engine.query("Thái Tông thời Lý", mode="ACADEMIC_RESEARCH")
        self.assertEqual(r_ly["status"], "RESOLVED")
        self.assertEqual([m["entity_id"] for m in r_ly["matched_entities"]], ["P00006"])

        r_stu = self.engine.query("Trần Quốc Tuấn", mode="STUDENT_EXAM_PREP")
        r_aca = self.engine.query("Trần Quốc Tuấn", mode="ACADEMIC_RESEARCH")
        self.assertEqual(r_stu["top_sources"][0]["book_title"], "Sách giáo khoa Lịch sử và Địa lí 7")
        self.assertEqual(r_aca["top_sources"][0]["book_title"], "Đại Việt sử ký toàn thư")

    def test_f2_ver2_given_name_coalescing(self) -> None:
        s = PortableKnowledgeStore()
        s.add_chunk_record(
            chunk_id="c1",
            text="Trần Thủ Độ giữ chức Thái sư thời nhà Trần.",
            source_title="Đại Việt sử ký toàn thư",
            entities=[{"local_id": "e1", "canonical_name": "Trần Thủ Độ", "entity_type": "Person"}],
            relations=[],
            context_year=1230,
        )
        s.add_chunk_record(
            chunk_id="c2",
            text="Thủ Độ chỉ huy dẹp loạn các sứ quân đầu thời Trần.",
            source_title="Khâm định Việt sử thông giám cương mục",
            entities=[{"local_id": "e1", "canonical_name": "Thủ Độ", "entity_type": "Person"}],
            relations=[],
            context_year=1228,
        )
        s.finalize_indexes()
        eng = Flow2RetrievalEngine(s)
        r = eng.query("Trần Thủ Độ", mode="ACADEMIC_RESEARCH")
        self.assertEqual(r["status"], "RESOLVED")
        self.assertEqual(r["matched_entities"][0]["chunk_count"], 2)
        self.assertIn("CORROBORATED_MULTI_SOURCE", r["corroboration_flags"])

    def test_f2_ver3_dynasty_core_veto_and_chronicle_plus_folk_flag(self) -> None:
        s = PortableKnowledgeStore()
        s.add_chunk_record(
            chunk_id="c_tien_le",
            text="Lê Hoàn lập ra nhà Tiền Lê năm 980.",
            source_title="Đại Việt sử ký toàn thư",
            entities=[{"local_id": "e1", "canonical_name": "nhà Tiền Lê", "entity_type": "Group"}],
            relations=[],
            context_year=980,
        )
        s.add_chunk_record(
            chunk_id="c_lot_cm",
            text="Sử cũ chép Lý Ông Trọng người huyện Từ Liêm.",
            source_title="Khâm định Việt sử thông giám cương mục",
            entities=[{"local_id": "e1", "canonical_name": "Lý Ông Trọng", "entity_type": "Person"}],
            relations=[],
        )
        s.add_chunk_record(
            chunk_id="c_lot_vdul",
            text="Truyện Lý Ông Trọng được chép trong Việt điện u linh tập.",
            source_title="Việt điện u linh tập",
            entities=[{"local_id": "e1", "canonical_name": "Lý Ông Trọng", "entity_type": "Person"}],
            relations=[],
        )
        s.finalize_indexes()
        eng = Flow2RetrievalEngine(s)
        # Nhà Tiền Lý KHÔNG được gợi ý nhầm sang nhà Tiền Lê!
        r_veto = eng.query("Nhà Tiền Lý")
        self.assertEqual(r_veto["status"], "NOT_FOUND")
        self.assertEqual(r_veto["did_you_mean"], [])

        # Lý Ông Trọng có 1 chính sử (Cương mục) + 1 dã sử (Việt điện u linh) -> CORROBORATED_CHRONICLE_AND_FOLK
        r_lot = eng.query("Lý Ông Trọng", mode="ACADEMIC_RESEARCH")
        self.assertEqual(r_lot["status"], "RESOLVED")
        self.assertIn("CORROBORATED_CHRONICLE_AND_FOLK", r_lot["corroboration_flags"])
        self.assertEqual(r_lot["top_sources"][0]["book_title"], "Khâm định Việt sử thông giám cương mục")




if __name__ == "__main__":
    unittest.main()
