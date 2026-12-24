# -*- coding: utf-8 -*-
"""Unit tests cho cơ chế Selective Bounded-ADD (F1_ver4) — đảm bảo 0 hồi quy F1_ver3 & 100% Schema Conformance."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.labeled_data import check_case
from pipeline.routing import ItemRoutingPlan
from services.arbiter_client import ArbiterConfig, build_verify_bounded_add_prompt
from services.flow1_ingestion import (
    BoundedAddConfig,
    Flow1IngestionPipeline,
    G5KnowledgeBase,
    RawItemExtraction,
    evaluate_bounded_add_trigger,
)


def _dummy_plan(n_fast: int, n_arb: int, n_hitl: int) -> ItemRoutingPlan:
    return ItemRoutingPlan(
        fast_path_entities=[{"local_id": f"f{i}", "entity_type": "Person", "canonical_name": f"P{i}", "start": 0, "end": 2} for i in range(n_fast)],
        arbiter_entities=[{"local_id": f"a{i}", "entity_type": "Person", "canonical_name": f"A{i}", "start": 0, "end": 2} for i in range(n_arb)],
        hitl_entities=[{"local_id": f"h{i}", "entity_type": "Person", "canonical_name": f"H{i}", "start": 0, "end": 2} for i in range(n_hitl)],
        fast_path_relations=[],
        arbiter_relations=[],
        hitl_relations=[],
        rejected_relations=[],
    )


class _StubExtractor:
    def __init__(self, entities: list[dict], relations: list[dict] | None = None) -> None:
        self._entities = entities
        self._relations = relations or []

    def extract_items(self, text: str) -> RawItemExtraction:
        return RawItemExtraction(
            entities=[dict(e) for e in self._entities],
            relations=[dict(r) for r in self._relations],
            hard_flags=[],
        )


class TestBoundedAdd(unittest.TestCase):
    def test_trigger_disabled_by_default(self) -> None:
        plan = _dummy_plan(1, 1, 4)
        res = evaluate_bounded_add_trigger("x" * 500, plan, BoundedAddConfig(enabled=False))
        self.assertFalse(res["enabled"])
        self.assertFalse(res["triggered"])
        self.assertEqual(res["reasons"], [])

    def test_trigger_dense_low_hitl_stays_verify_only(self) -> None:
        plan = _dummy_plan(7, 2, 1)  # 1/10 = 10% HITL, density = 10/500ch
        res = evaluate_bounded_add_trigger("x" * 500, plan, BoundedAddConfig(enabled=True))
        self.assertTrue(res["enabled"])
        self.assertFalse(res["triggered"])

    def test_trigger_high_hitl_ratio(self) -> None:
        plan = _dummy_plan(4, 2, 3)  # 3/9 = 33.3% >= 20% and >= 2
        res = evaluate_bounded_add_trigger("x" * 400, plan, BoundedAddConfig(enabled=True))
        self.assertTrue(res["triggered"])
        self.assertTrue(any("high_hitl_ratio" in r for r in res["reasons"]))

    def test_trigger_low_density_and_sparse(self) -> None:
        plan = _dummy_plan(3, 0, 0)  # 3 entities in 600 chars -> 2.5/500ch < 4.5 and <= 4
        res = evaluate_bounded_add_trigger("x" * 600, plan, BoundedAddConfig(enabled=True))
        self.assertTrue(res["triggered"])
        self.assertTrue(any("low_entity_density" in r for r in res["reasons"]))
        self.assertTrue(any("very_sparse_entities" in r for r in res["reasons"]))

    def test_bounded_add_prompt_has_no_unreplaced_placeholders(self) -> None:
        prompt = build_verify_bounded_add_prompt(
            "Năm 1288, Trần Quốc Tuấn chỉ huy trận Bạch Đằng đánh tan quân Nguyên.",
            verified_entities=[{"local_id": "e1", "entity_type": "TimeSpan", "canonical_name": "Năm 1288"}],
            arbiter_entities=[],
            arbiter_relations=[],
            hitl_entities=[{"local_id": "e2", "entity_type": "Person", "canonical_name": "Trần Quốc Tuấn"}],
            trigger_reason="high_hitl_ratio(2/4=50%)",
            max_add_entities=5,
            max_add_relations=4,
        )
        self.assertNotIn("<<<", prompt)
        self.assertIn("high_hitl_ratio(2/4=50%)", prompt)
        self.assertIn("Tối đa `5`", prompt)
        self.assertIn("Tối đa `4`", prompt)

    def test_schema_safe_bounded_add_accepts_valid_and_quarantines_invalid(self) -> None:
        text = (
            "Năm 1288, dưới sự lãnh đạo của nhà vua và Hưng Đạo Vương Trần Quốc Tuấn, "
            "quân dân Đại Việt đã đánh tan quân Nguyên trong trận Bạch Đằng năm 1288 tại sông Bạch Đằng. "
            "Chiến thắng oanh liệt này chấm dứt hoàn toàn mộng xâm lăng của nhà Nguyên ở phương Nam."
        )
        # Sparse PhoBERT output (only 2 high-conf entities in >250 chars -> triggers low_entity_density + very_sparse_entities!)
        s_t = text.index("Năm 1288")
        s_p = text.index("sông Bạch Đằng")
        stub_ents = [
            {"local_id": "e1", "entity_type": "TimeSpan", "canonical_name": "Năm 1288", "start": s_t, "end": s_t + len("Năm 1288"), "confidence": 0.95},
            {"local_id": "e2", "entity_type": "Place", "canonical_name": "sông Bạch Đằng", "start": s_p, "end": s_p + len("sông Bạch Đằng"), "confidence": 0.92},
        ]

        mock_arbiter_resp = {
            "provider": "mock_live",
            "model": "gemini-3-flash-preview",
            "usage": {"prompt_tokens": 500, "completion_tokens": 120, "total_tokens": 620},
            "entity_decisions": [],
            "relation_decisions": [],
            "added_entities": [
                # Valid Person
                {"local_id": "add_e1", "entity_type": "Person", "canonical_name": "Trần Quốc Tuấn", "reason": "Nhân vật trung tâm bị bỏ sót"},
                # Valid Event (>= 3 words)
                {"local_id": "add_e2", "entity_type": "Event", "canonical_name": "trận Bạch Đằng năm 1288", "reason": "Sự kiện chính bị bỏ sót"},
                # Hallucination (not verbatim in text) -> MUST BE QUARANTINED
                {"local_id": "add_e3", "entity_type": "Person", "canonical_name": "Ô Mã Nhi", "reason": "Bịa ngoài văn bản"},
                # Generic pronoun -> MUST BE QUARANTINED
                {"local_id": "add_e4", "entity_type": "Person", "canonical_name": "nhà vua", "reason": "Danh từ chung"},
                # Truncated Event (<= 2 words) -> MUST BE QUARANTINED
                {"local_id": "add_e5", "entity_type": "Event", "canonical_name": "đánh tan", "reason": "Cụt 2 từ"},
                # Duplicate of existing e2 -> MUST BE DEDUPLICATED & ALIASED
                {"local_id": "add_e6", "entity_type": "Place", "canonical_name": "sông Bạch Đằng", "reason": "Trùng e2"},
            ],
            "added_relations": [
                # Valid COMMANDED (add_e1 Person -> add_e2 Event)
                {
                    "head_local_id": "add_e1",
                    "relation_type": "COMMANDED",
                    "tail_local_id": "add_e2",
                    "quote": "Trần Quốc Tuấn, quân dân Đại Việt đã đánh tan quân Nguyên trong trận Bạch Đằng năm 1288",
                    "reason": "Trực tiếp trong văn bản",
                },
                # Valid TOOK_PLACE_AT referencing deduplicated alias add_e6 -> must remap to e2!
                {
                    "head_local_id": "add_e2",
                    "relation_type": "TOOK_PLACE_AT",
                    "tail_local_id": "add_e6",
                    "quote": "trận Bạch Đằng năm 1288 tại sông Bạch Đằng",
                    "reason": "Địa điểm trận đánh",
                },
                # Invalid pair COMMANDED (Person -> Place) -> MUST BE QUARANTINED
                {
                    "head_local_id": "add_e1",
                    "relation_type": "COMMANDED",
                    "tail_local_id": "e2",
                    "quote": "Trần Quốc Tuấn, quân dân Đại Việt đã đánh tan quân Nguyên trong trận Bạch Đằng năm 1288 tại sông Bạch Đằng",
                    "reason": "Sai schema Person->Place",
                },
                # Non-verbatim quote -> MUST BE QUARANTINED
                {
                    "head_local_id": "add_e2",
                    "relation_type": "OCCURRED_DURING",
                    "tail_local_id": "e1",
                    "quote": "Câu trích bịa đặt không có trong văn bản",
                    "reason": "Quote bịa",
                },
            ],
        }

        pipe = Flow1IngestionPipeline(
            extractor=_StubExtractor(stub_ents),
            kb=G5KnowledgeBase(use_static_seed=False),
            arbiter_config=ArbiterConfig.from_env({"ARBITER_MODE": "mock"}),
            use_db_prior=False,
            use_db_verify=False,
            bounded_add_config=BoundedAddConfig(enabled=True, max_add_entities=6, max_add_relations=6),
        )

        with patch("services.flow1_ingestion.verify_candidates", return_value=mock_arbiter_resp) as m_call:
            rec = pipe.process_chunk(text, chunk_id="test_badd_01", run_arbiter=True, persist_db=False)
            self.assertTrue(m_call.called)
            self.assertTrue(m_call.call_args.kwargs["allow_bounded_add"])

        self.assertTrue(rec["bounded_add"]["triggered"])
        self.assertEqual(rec["bounded_add"]["added_entities_accepted"], 2)  # Trần Quốc Tuấn + trận Bạch Đằng năm 1288
        self.assertEqual(rec["bounded_add"]["added_relations_accepted"], 2)  # COMMANDED + TOOK_PLACE_AT (remapped to e2)
        self.assertEqual(rec["bounded_add"]["added_quarantined"], 5)  # 3 bad entities + 2 bad relations
        self.assertEqual(rec["schema_errors"], [])
        self.assertTrue(rec["schema_valid"])

        # Double check via check_case()
        errs = check_case({
            "case_id": "test_badd_01",
            "text": text,
            "entities": [
                {"local_id": e["local_id"], "entity_type": e["entity_type"], "canonical_name": e["canonical_name"], "start": e["start"], "end": e["end"]}
                for e in rec["verified_entities"]
            ],
            "relations": [
                {"head_local_id": r["head_local_id"], "relation_type": r["relation_type"], "tail_local_id": r["tail_local_id"], "quote": r["quote"], "start": r["start"], "end": r["end"]}
                for r in rec["verified_relations"]
            ],
        })
        self.assertEqual(errs, [])


if __name__ == "__main__":
    unittest.main()
