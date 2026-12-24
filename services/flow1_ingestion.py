# -*- coding: utf-8 -*-
"""Luồng 1 (Write / Ingestion Path): Đọc văn bản -> Chuẩn hóa -> PhoBERT V10-AL -> G5 -> Cổng 3 nhánh -> Vertex/DeepSeek Arbiter -> Staging/DB."""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

import numpy as np

from pipeline.finetune.calibration import apply_re_rejection_threshold, softmax_logits
from pipeline.finetune.dataset_prep import (
    ATOMIC_BIO_LABELS,
    COMPOSITE_BIO_LABELS,
    DEFAULT_MAX_LOCATED_IN_CHAR_DIST,
    RE_LABEL_TO_ID,
    RE_LABELS,
    apply_gazetteer_postprocessing,
    build_extraction_payload,
    decode_dual_layer_bio,
    format_re_label,
    is_valid_re_candidate_pair,
    render_typed_marker_text,
    tokenize_with_offsets,
    viterbi_decode_bio,
)
from pipeline.hard_flags import collect_hard_flags
from pipeline.labeled_data import check_case
from pipeline.routing import ItemRoutingPlan, route_extraction_items
from schema.catalogs import EntityType, FAMILY_ROLES, PLACE_ROLES, RELATION_PAIRS, check_relation
from services.arbiter_client import ArbiterConfig, ArbiterError, verify_candidates
from services.chunk_service import chunk_document
from services.normalize_service import normalize_text
from services.resolve_service import (
    AMBIGUOUS_TITLES,
    compute_token_idf,
    is_ambiguous_surface,
    normalize_surface,
    score_candidates_g2,
)

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT_DIR = ROOT_DIR / "models" / "phobert_v10_al" / "phobert_seed_2026"
DEFAULT_BASELINE_DIR = ROOT_DIR / "data" / "eval" / "finetune_runs" / "local_baseline"
DEFAULT_KB_PATH = ROOT_DIR / "data" / "gold" / "resolve" / "kb_entities.json"
DEFAULT_FLOW1_MIN_REL_PROB = 0.75


DEFAULT_PHOBERT_BASE_CONFIG: dict[str, Any] = {
    "architectures": ["RobertaModel"],
    "model_type": "roberta",
    "vocab_size": 64001,
    "hidden_size": 768,
    "num_hidden_layers": 12,
    "num_attention_heads": 12,
    "intermediate_size": 3072,
    "hidden_act": "gelu",
    "hidden_dropout_prob": 0.1,
    "attention_probs_dropout_prob": 0.1,
    "max_position_embeddings": 258,
    "type_vocab_size": 1,
    "initializer_range": 0.02,
    "layer_norm_eps": 1e-5,
    "pad_token_id": 1,
    "bos_token_id": 0,
    "eos_token_id": 2,
    "position_embedding_type": "absolute",
    "use_cache": True,
}


def load_project_env(env_path: Path | None = None) -> None:
    """Nạp biến môi trường từ .env của dự án (không cần .hf.env, không ghi đè biến đã có)."""
    target = env_path or (ROOT_DIR / ".env")
    if not target.exists():
        return
    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        k = key.strip()
        v = value.strip().strip('"').strip("'")
        if v:
            os.environ.setdefault(k, v)


@dataclass(frozen=True)
class RawItemExtraction:
    """Kết quả trích xuất cấp hạng mục kèm xác suất đã hiệu chuẩn."""

    entities: list[dict[str, Any]]
    relations: list[dict[str, Any]]
    hard_flags: list[str]


class ItemExtractor(Protocol):
    def extract_items(self, text: str) -> RawItemExtraction:
        ...


class PhobertV10ALExtractor:
    """Nạp checkpoint PhoBERT V10-AL (seed=2026) và trả xác suất hiệu chuẩn từng thực thể/quan hệ."""

    def __init__(
        self,
        checkpoint_dir: Path | None = None,
        *,
        device: str | None = None,
        min_rel_prob_override: float | None = None,
        min_tail_rel_prob_override: float | None = None,
    ) -> None:
        self.checkpoint_dir = Path(checkpoint_dir or DEFAULT_CHECKPOINT_DIR)
        self._device = device
        if min_rel_prob_override is None:
            env_val = os.environ.get("FLOW1_MIN_REL_PROB", "").strip()
            self._min_rel_prob_override: float | None = (
                float(env_val) if env_val else DEFAULT_FLOW1_MIN_REL_PROB
            )
        else:
            self._min_rel_prob_override = float(min_rel_prob_override)
        self._min_tail_rel_prob_override: float | None = (
            float(min_tail_rel_prob_override) if min_tail_rel_prob_override is not None else None
        )
        self._meta_head_base: float = 0.61
        self._meta_tail_base: float | None = None
        self._loaded = False
        self._torch: Any = None
        self._tokenizer: Any = None
        self._ner_model: Any = None
        self._re_model: Any = None
        self._meta: dict[str, Any] = {}

    def set_re_threshold(
        self,
        min_rel_prob: float,
        min_tail_rel_prob: float | None = None,
    ) -> tuple[float, float | None]:
        """Điều chỉnh ngưỡng lọc RE (giữ nguyên khoảng chênh 2 bậc head/tail khi không chỉ định riêng tail)."""
        head_th = float(min_rel_prob)
        if min_tail_rel_prob is not None:
            tail_th: float | None = float(min_tail_rel_prob)
        elif self._meta_tail_base is not None:
            tier_gap = max(0.0, self._meta_head_base - self._meta_tail_base)
            tail_th = round(max(0.0, head_th - tier_gap), 4)
        else:
            tail_th = None
        self._min_rel_prob_override = head_th
        self._min_tail_rel_prob_override = tail_th
        if self._meta:
            self._meta["min_rel_prob"] = head_th
            if tail_th is not None:
                self._meta["min_tail_rel_prob"] = tail_th
        return head_th, tail_th

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        if not (self.checkpoint_dir / "metadata.json").exists():
            raise FileNotFoundError(
                f"Không tìm thấy checkpoint PhoBERT V10-AL tại {self.checkpoint_dir}"
            )
        import sys
        import types

        os.environ.setdefault("USE_TF", "0")
        os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
        if os.name == "nt" and "torch" not in sys.modules:
            # Tránh lỗi access violation của C-extension optree/torchvision khi chạy CPU trên Windows
            sys.modules.setdefault("optree", None)  # type: ignore[arg-type]
            sys.modules.setdefault("torchvision", None)  # type: ignore[arg-type]
        import torch
        import torch.nn as nn
        if os.name == "nt" and sys.modules.get("optree") is None:
            for _mod_name in (
                "torch.nn.attention.flex_attention",
                "torch._dynamo",
                "torch._dynamo._trace_wrapped_higher_order_op",
            ):
                if _mod_name not in sys.modules:
                    _m = types.ModuleType(_mod_name)
                    _m.__path__ = []  # type: ignore[attr-defined]
                    _m.BlockMask = object  # type: ignore[attr-defined]
                    _m.create_block_mask = None  # type: ignore[attr-defined]
                    _m.flex_attention = None  # type: ignore[attr-defined]
                    _m.TransformGetItemToIndex = object  # type: ignore[attr-defined]
                    _m.is_compiling = lambda: False  # type: ignore[attr-defined]
                    _m.disable = lambda fn=None, *a, **kw: (fn if fn is not None else (lambda f: f))  # type: ignore[attr-defined]
                    _m.allow_in_graph = lambda f: f  # type: ignore[attr-defined]
                    sys.modules[_mod_name] = _m
        from transformers import AutoTokenizer, RobertaConfig, RobertaModel

        dev = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
        meta = json.loads((self.checkpoint_dir / "metadata.json").read_text(encoding="utf-8"))
        meta = {**meta, "use_gazetteer": False}

        cfg_path = self.checkpoint_dir / "config.json"
        if cfg_path.exists():
            raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        else:
            raw_cfg = dict(DEFAULT_PHOBERT_BASE_CONFIG)

        ner_sd = torch.load(self.checkpoint_dir / "ner_model.pt", map_location=dev)
        re_sd = torch.load(self.checkpoint_dir / "re_model.pt", map_location=dev)

        ner_vocab = int(ner_sd["encoder.embeddings.word_embeddings.weight"].shape[0])
        re_vocab = int(re_sd["encoder.embeddings.word_embeddings.weight"].shape[0])
        ner_has_pooler = "encoder.pooler.dense.weight" in ner_sd
        re_has_pooler = "encoder.pooler.dense.weight" in re_sd

        cfg_ner = RobertaConfig(**{**raw_cfg, "vocab_size": ner_vocab})
        cfg_re = RobertaConfig(**{**raw_cfg, "vocab_size": re_vocab})

        ner_encoder = RobertaModel(cfg_ner, add_pooling_layer=ner_has_pooler)
        re_encoder = RobertaModel(cfg_re, add_pooling_layer=re_has_pooler)

        class _OfflinePhoBertDualLayerNER(nn.Module):
            def __init__(self, encoder: nn.Module, num_atomic: int, num_composite: int) -> None:
                super().__init__()
                self.encoder = encoder
                hidden = encoder.config.hidden_size
                self.drop = nn.Dropout(0.1)
                self.head_atomic = nn.Linear(hidden, num_atomic)
                self.head_composite = nn.Linear(hidden, num_composite)
                self.crf_atomic_trans = nn.Parameter(torch.zeros(num_atomic, num_atomic))
                self.crf_composite_trans = nn.Parameter(torch.zeros(num_composite, num_composite))

            def forward(self, input_ids: Any, attention_mask: Any):
                out = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
                feat = self.drop(out)
                return self.head_atomic(feat), self.head_composite(feat)

        class _OfflinePhoBertTypedMarkerRE(nn.Module):
            def __init__(self, encoder: nn.Module, num_labels: int) -> None:
                super().__init__()
                self.encoder = encoder
                hidden = encoder.config.hidden_size
                self.drop = nn.Dropout(0.1)
                self.classifier = nn.Linear(hidden * 3, num_labels)

            def forward(self, input_ids: Any, attention_mask: Any, head_pos: Any, tail_pos: Any):
                seq = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
                batch_idx = torch.arange(seq.size(0), device=seq.device)
                cls_vec = seq[:, 0, :]
                h_vec = seq[batch_idx, head_pos, :]
                t_vec = seq[batch_idx, tail_pos, :]
                pair_vec = self.drop(torch.cat([cls_vec, h_vec, t_vec], dim=-1))
                return self.classifier(pair_vec)

        tokenizer = AutoTokenizer.from_pretrained(
            str(self.checkpoint_dir / "tokenizer"),
            use_fast=False,
            local_files_only=True,
        )
        ner_model = _OfflinePhoBertDualLayerNER(
            ner_encoder, len(ATOMIC_BIO_LABELS), len(COMPOSITE_BIO_LABELS)
        )
        re_model = _OfflinePhoBertTypedMarkerRE(re_encoder, len(RE_LABELS))
        ner_model.load_state_dict(ner_sd, strict=True)
        re_model.load_state_dict(re_sd, strict=True)
        ner_model.to(dev).eval()
        re_model.to(dev).eval()

        self._torch = torch
        self._device = dev
        self._tokenizer = tokenizer
        self._ner_model = ner_model
        self._re_model = re_model
        self._meta = meta
        self._meta_head_base = float(meta.get("min_rel_prob", 0.35))
        raw_tail = meta.get("min_tail_rel_prob")
        self._meta_tail_base = float(raw_tail) if raw_tail is not None else None
        if self._min_rel_prob_override is not None:
            self.set_re_threshold(self._min_rel_prob_override, self._min_tail_rel_prob_override)
        self._ner_cache: dict[str, list[dict[str, Any]]] = {}
        self._re_logit_cache: dict[str, np.ndarray] = {}
        self._loaded = True

    def extract_items(self, text: str) -> RawItemExtraction:
        self._ensure_loaded()
        from pipeline.finetune.train_phobert import _encode_ner_windows

        torch = self._torch
        if text in self._ner_cache:
            entities = [dict(e) for e in self._ner_cache[text]]
        else:
            tokens = tokenize_with_offsets(text, word_segmenter=None)
            if not tokens:
                return RawItemExtraction(entities=[], relations=[], hard_flags=collect_hard_flags(text, []))

            dummy_case = {"case_id": "flow1", "text": text, "entities": []}
            wins = _encode_ner_windows(dummy_case, self._tokenizer, word_segmenter=None)
            best_a_probs: dict[int, np.ndarray] = {}
            best_c_probs: dict[int, np.ndarray] = {}
            best_a_conf: dict[int, float] = {}
            best_c_conf: dict[int, float] = {}

            with torch.no_grad():
                for w in wins:
                    trim = max(2, sum(int(x) for x in w["attention_mask"]))
                    la, lc = self._ner_model(
                        torch.tensor([w["input_ids"][:trim]], device=self._device),
                        torch.tensor([w["attention_mask"][:trim]], device=self._device),
                    )
                    pa = softmax_logits(la[0].cpu().numpy(), self._meta.get("temperature_ner_atomic", 1.0))
                    pc = softmax_logits(lc[0].cpu().numpy(), self._meta.get("temperature_ner_composite", 1.0))
                    for tok_idx, sw_pos in w["tok_positions"]:
                        p_a = float(np.max(pa[sw_pos]))
                        p_c = float(np.max(pc[sw_pos]))
                        if tok_idx not in best_a_probs or p_a > best_a_conf[tok_idx]:
                            best_a_probs[tok_idx] = pa[sw_pos]
                            best_a_conf[tok_idx] = p_a
                        if tok_idx not in best_c_probs or p_c > best_c_conf[tok_idx]:
                            best_c_probs[tok_idx] = pc[sw_pos]
                            best_c_conf[tok_idx] = p_c

            probs_seq_a = [best_a_probs[i] for i in range(len(tokens))]
            probs_seq_c = [best_c_probs[i] for i in range(len(tokens))]
            tags_a = viterbi_decode_bio(tokens, probs_seq_a, ATOMIC_BIO_LABELS)
            tags_c = viterbi_decode_bio(tokens, probs_seq_c, COMPOSITE_BIO_LABELS)
            confs_a = [best_a_conf[i] for i in range(len(tokens))]
            confs_c = [best_c_conf[i] for i in range(len(tokens))]
            entities = decode_dual_layer_bio(text, tokens, tags_a, tags_c, confs_a, confs_c)
            if self._meta.get("use_gazetteer", False):
                entities = apply_gazetteer_postprocessing(text, entities)
            self._ner_cache[text] = [dict(e) for e in entities]

        flat_entities, flat_relations = self.score_relations_for_entities(text, entities)
        proposed = [r["relation_type"] for r in flat_relations]
        return RawItemExtraction(
            entities=flat_entities,
            relations=flat_relations,
            hard_flags=collect_hard_flags(text, proposed),
        )

    def score_relations_for_entities(
        self,
        text: str,
        entities: Sequence[Mapping[str, Any]],
        *,
        relation_priors: Mapping[tuple[str, str], set[str]] | None = None,
        prior_logit_bonus: float = 1.25,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Chấm điểm RE trên tập thực thể (hỗ trợ cộng prior logit từ các quan hệ VERIFIED trong DB)."""
        self._ensure_loaded()
        from pipeline.finetune.train_phobert import _encode_re_input

        torch = self._torch
        ent_list = [
            {
                "local_id": str(e["local_id"]),
                "entity_type": str(e["entity_type"]),
                "canonical_name": (
                    e["canonical_name"]["value"]
                    if isinstance(e.get("canonical_name"), Mapping)
                    else str(e.get("canonical_name") or text[int(e["start"]): int(e["end"])])
                ),
                "start": int(e["start"]),
                "end": int(e["end"]),
                "confidence": float(e.get("confidence", 0.0)),
                "db_recovered": bool(e.get("db_recovered", False)),
            }
            for e in entities
        ]

        rel_preds: list[dict[str, Any]] = []
        rel_conf_by_key: dict[tuple[str, str, str], float] = {}
        if len(ent_list) >= 2:
            max_loc_dist = int(
                self._meta.get("max_located_in_char_dist", DEFAULT_MAX_LOCATED_IN_CHAR_DIST)
            )
            max_pair_dist = int(self._meta.get("max_re_pair_char_dist", 240))
            tail_ids_set = set(self._meta.get("tail_class_ids") or []) or None
            min_tail_prob = self._meta.get("min_tail_rel_prob")
            cands = []
            for h in ent_list:
                for t in ent_list:
                    char_dist = max(0, max(int(t["start"]) - int(h["end"]), int(h["start"]) - int(t["end"])))
                    if char_dist > max_pair_dist:
                        continue
                    if is_valid_re_candidate_pair(text, h, t, max_located_in_char_dist=max_loc_dist):
                        cands.append(
                            (h, t, h["local_id"], t["local_id"], render_typed_marker_text(text, h, t))
                        )

            # Gom mini-batch 32 cặp và cắt độ dài động theo câu dài nhất trong batch (nhanh gấp ~12x trên CPU)
            uncached_marked = list({m for _, _, _, _, m in cands if m not in self._re_logit_cache})
            if uncached_marked:
                encoded = [(m, *_encode_re_input(m, self._tokenizer)) for m in uncached_marked]
                re_bs = 32
                with torch.no_grad():
                    for start_i in range(0, len(encoded), re_bs):
                        chunk_enc = encoded[start_i : start_i + re_bs]
                        max_l = max(max(2, sum(int(x) for x in msk)) for _, _, msk, _, _ in chunk_enc)
                        b_ids = [ids[:max_l] for _, ids, _, _, _ in chunk_enc]
                        b_msk = [msk[:max_l] for _, _, msk, _, _ in chunk_enc]
                        b_hp = [min(hp, max_l - 1) for _, _, _, hp, _ in chunk_enc]
                        b_tp = [min(tp, max_l - 1) for _, _, _, _, tp in chunk_enc]
                        batch_logits = self._re_model(
                            torch.tensor(b_ids, device=self._device),
                            torch.tensor(b_msk, device=self._device),
                            torch.tensor(b_hp, device=self._device),
                            torch.tensor(b_tp, device=self._device),
                        ).cpu().numpy().astype(np.float64)
                        for row_i, (m_str, _, _, _, _) in enumerate(chunk_enc):
                            self._re_logit_cache[m_str] = batch_logits[row_i].copy()

            for h_ent, t_ent, h_id, t_id, marked in cands:
                logits = self._re_logit_cache[marked][None, :].copy()
                if relation_priors:
                    h_norm = normalize_surface(h_ent["canonical_name"])
                    t_norm = normalize_surface(t_ent["canonical_name"])
                    for lbl in relation_priors.get((h_norm, t_norm), ()):
                        cid = RE_LABEL_TO_ID.get(lbl)
                        if cid is not None and cid > 0:
                            logits[0, cid] += float(prior_logit_bonus)
                probs = softmax_logits(logits, self._meta.get("temperature_re", 1.0))[0]
                cls_id, conf = apply_re_rejection_threshold(
                    probs,
                    min_rel_prob=float(self._meta.get("min_rel_prob", 0.35)),
                    tail_class_ids=tail_ids_set,
                    min_tail_rel_prob=min_tail_prob,
                )
                label = RE_LABELS[cls_id]
                rel_preds.append({
                    "head_local_id": h_id,
                    "tail_local_id": t_id,
                    "label": label,
                    "confidence": conf,
                })
                if label != "NO_RELATION":
                    rtype = label.split(":", 1)[0]
                    key = (h_id, rtype, t_id)
                    if key not in rel_conf_by_key or conf > rel_conf_by_key[key]:
                        rel_conf_by_key[key] = float(conf)

        payload = build_extraction_payload(text, ent_list, rel_preds)
        ent_meta_map = {e["local_id"]: e for e in ent_list}

        flat_entities: list[dict[str, Any]] = []
        for ent in payload["entities"]:
            cn = ent["canonical_name"]
            eid = ent["local_id"]
            src_meta = ent_meta_map.get(eid, {})
            flat_entities.append({
                "local_id": eid,
                "entity_type": ent["entity_type"],
                "canonical_name": cn["value"],
                "start": int(cn["start"]),
                "end": int(cn["end"]),
                "confidence": round(float(src_meta.get("confidence", 0.0)), 4),
                **({"db_recovered": True} if src_meta.get("db_recovered") else {}),
            })

        flat_relations: list[dict[str, Any]] = []
        for rel in payload["relations"]:
            key = (rel["head_local_id"], rel["relation_type"], rel["tail_local_id"])
            row = dict(rel)
            row["confidence"] = round(float(rel_conf_by_key.get(key, 0.0)), 4)
            flat_relations.append(row)
        return flat_entities, flat_relations


class BaselineItemExtractor:
    """Bộ trích xuất cục bộ (Linear Dual-Layer NER + Pair-Context RE, không cần PyTorch)."""

    def __init__(self, artifact_dir: Path | None = None) -> None:
        self.artifact_dir = Path(artifact_dir or DEFAULT_BASELINE_DIR)
        self._inner: Any = None

    def _ensure_loaded(self) -> None:
        if self._inner is not None:
            return
        from pipeline.finetune.phobert_extractor import TrainedBaselineExtractor

        self._inner = TrainedBaselineExtractor(self.artifact_dir, use_gazetteer=False)

    def extract_items(self, text: str) -> RawItemExtraction:
        self._ensure_loaded()
        from pipeline.finetune.dataset_prep import extract_token_features

        inner = self._inner
        tokens = tokenize_with_offsets(text)
        if not tokens:
            return RawItemExtraction(entities=[], relations=[], hard_flags=collect_hard_flags(text, []))

        feats = [extract_token_features(tokens, i, inner.lexicon) for i in range(len(tokens))]
        x_ner = inner.ner_vec.transform(feats)

        logits_a = inner.clf_atomic.decision_function(x_ner)
        if logits_a.ndim == 1:
            logits_a = np.stack([-logits_a, logits_a], axis=-1)
        probs_a = softmax_logits(logits_a, temperature=inner.t_ner_atomic)
        tags_a = viterbi_decode_bio(tokens, probs_a, ATOMIC_BIO_LABELS)
        confs_a = [float(np.max(row)) for row in probs_a]

        logits_c = inner.clf_composite.decision_function(x_ner)
        if logits_c.ndim == 1:
            logits_c = np.stack([-logits_c, logits_c], axis=-1)
        probs_c = softmax_logits(logits_c, temperature=inner.t_ner_composite)
        tags_c = viterbi_decode_bio(tokens, probs_c, COMPOSITE_BIO_LABELS)
        confs_c = [float(np.max(row)) for row in probs_c]

        entities = decode_dual_layer_bio(text, tokens, tags_a, tags_c, confs_a, confs_c)
        flat_entities, flat_relations = self.score_relations_for_entities(text, entities)
        proposed = [r["relation_type"] for r in flat_relations]
        return RawItemExtraction(
            entities=flat_entities,
            relations=flat_relations,
            hard_flags=collect_hard_flags(text, proposed),
        )

    def score_relations_for_entities(
        self,
        text: str,
        entities: Sequence[Mapping[str, Any]],
        *,
        relation_priors: Mapping[tuple[str, str], set[str]] | None = None,
        prior_logit_bonus: float = 1.25,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        self._ensure_loaded()
        del prior_logit_bonus
        inner = self._inner
        ent_list = [
            {
                "local_id": str(e["local_id"]),
                "entity_type": str(e["entity_type"]),
                "canonical_name": (
                    e["canonical_name"]["value"]
                    if isinstance(e.get("canonical_name"), Mapping)
                    else str(e.get("canonical_name") or text[int(e["start"]): int(e["end"])])
                ),
                "start": int(e["start"]),
                "end": int(e["end"]),
                "confidence": float(e.get("confidence", 0.0)),
                "db_recovered": bool(e.get("db_recovered", False)),
            }
            for e in entities
        ]
        rel_preds, _ = inner.predict_relations_for_entities(text, ent_list)

        if relation_priors:
            ent_by_id = {e["local_id"]: e for e in ent_list}
            for pred in rel_preds:
                if pred["label"] != "NO_RELATION":
                    h_norm = normalize_surface(ent_by_id[pred["head_local_id"]]["canonical_name"])
                    t_norm = normalize_surface(ent_by_id[pred["tail_local_id"]]["canonical_name"])
                    if pred["label"] in relation_priors.get((h_norm, t_norm), ()):
                        pred["confidence"] = min(0.95, float(pred.get("confidence", 0.0)) + 0.12)

        rel_conf_by_key: dict[tuple[str, str, str], float] = {}
        for pred in rel_preds:
            label = pred["label"]
            if label != "NO_RELATION":
                rtype = label.split(":", 1)[0]
                key = (pred["head_local_id"], rtype, pred["tail_local_id"])
                conf = float(pred.get("confidence", 0.0))
                if key not in rel_conf_by_key or conf > rel_conf_by_key[key]:
                    rel_conf_by_key[key] = conf

        payload = build_extraction_payload(text, ent_list, rel_preds)
        ent_meta_map = {e["local_id"]: e for e in ent_list}

        flat_entities = [
            {
                "local_id": ent["local_id"],
                "entity_type": ent["entity_type"],
                "canonical_name": ent["canonical_name"]["value"],
                "start": int(ent["canonical_name"]["start"]),
                "end": int(ent["canonical_name"]["end"]),
                "confidence": round(float(ent_meta_map.get(ent["local_id"], {}).get("confidence", 0.0)), 4),
                **(
                    {"db_recovered": True}
                    if ent_meta_map.get(ent["local_id"], {}).get("db_recovered")
                    else {}
                ),
            }
            for ent in payload["entities"]
        ]
        flat_relations = []
        for rel in payload["relations"]:
            key = (rel["head_local_id"], rel["relation_type"], rel["tail_local_id"])
            row = dict(rel)
            row["confidence"] = round(float(rel_conf_by_key.get(key, 0.0)), 4)
            flat_relations.append(row)
        return flat_entities, flat_relations


_WORD_CHAR_RE = re.compile(r"[\wÀ-ỹ]", re.UNICODE)


def _is_word_boundary_match(text: str, start: int, end: int) -> bool:
    if start > 0 and _WORD_CHAR_RE.match(text[start - 1]):
        return False
    if end < len(text) and _WORD_CHAR_RE.match(text[end]):
        return False
    return True


def _ensure_raw_document_in_tx(
    cur: Any,
    *,
    chunk_id: str,
    source_title: str,
    text: str,
) -> None:
    """Đảm bảo raw_documents có bản ghi cho chunk_id trước khi ghi unresolved_mentions (tránh lỗi FK)."""
    cur.execute("SELECT 1 FROM raw_documents WHERE doc_id = %s", (chunk_id,))
    if cur.fetchone() is not None:
        return

    title = (source_title or "Sử liệu nạp qua Flow 1").strip()[:255]
    cur.execute("SELECT source_id FROM source_documents WHERE title = %s LIMIT 1", (title,))
    row = cur.fetchone()
    if row is not None:
        source_id = row["source_id"]
    else:
        cur.execute("SELECT next_entity_id('Source')")
        source_id = cur.fetchone()["next_entity_id"]
        cur.execute(
            """
            INSERT INTO dim_entities (entity_id, entity_type, canonical_name, canonical_rank, verification_status)
            VALUES (%s, 'Source', %s, 1, 'VERIFIED')
            ON CONFLICT (entity_id) DO NOTHING
            """,
            (source_id, title),
        )
        cur.execute(
            """
            INSERT INTO entity_sources (entity_id)
            VALUES (%s)
            ON CONFLICT (entity_id) DO NOTHING
            """,
            (source_id,),
        )
        cur.execute(
            """
            INSERT INTO source_documents (source_id, title, doc_status, doc_version)
            VALUES (%s, %s, 'ACTIVE', '1')
            ON CONFLICT (source_id) DO NOTHING
            """,
            (source_id, title),
        )

    checksum = hashlib.sha256(text.encode("utf-8")).hexdigest()
    cur.execute(
        """
        INSERT INTO raw_documents (doc_id, source_id, text, checksum)
        VALUES (%s, %s, %s, %s)
        ON CONFLICT (doc_id) DO NOTHING
        """,
        (chunk_id, source_id, text, checksum),
    )


class G5KnowledgeBase:
    """Bộ đối chiếu KB G5 hỗ trợ đồng bộ động các bản ghi VERIFIED từ PostgreSQL trước mỗi batch."""

    def __init__(
        self,
        kb_path: Path | None = None,
        *,
        use_static_seed: bool = True,
    ) -> None:
        self.kb_path = Path(kb_path or DEFAULT_KB_PATH)
        self.use_static_seed = use_static_seed
        self._static_kb: list[dict[str, Any]] = []
        self._kb: list[dict[str, Any]] = []
        self._idf_map: dict[str, float] = {}
        self._verified_surface_index: list[dict[str, Any]] = []
        self._verified_relation_priors: dict[tuple[str, str], set[str]] = {}
        self._verified_relations_list: list[dict[str, Any]] = []
        self._kb_by_id: dict[str, dict[str, Any]] = {}
        self._loaded = False

    @property
    def relation_priors(self) -> dict[tuple[str, str], set[str]]:
        self._ensure_loaded()
        return self._verified_relation_priors

    @property
    def size(self) -> int:
        self._ensure_loaded()
        return len(self._kb)

    def _rebuild_idf(self) -> None:
        corpus_names = [e["canonical_name"] for e in self._kb] + [
            a for e in self._kb for a in e.get("aliases", [])
        ]
        self._idf_map = compute_token_idf(corpus_names) if corpus_names else {}

    def _rebuild_surface_index(self, entities: Sequence[Mapping[str, Any]]) -> None:
        """Tạo chỉ mục nhận diện nhanh cho các danh xưng VERIFIED đa âm tiết không mơ hồ."""
        surface_types: dict[str, set[str]] = {}
        candidates: list[dict[str, Any]] = []
        for ent in entities:
            etype = str(ent["entity_type"])
            if etype == "TimeSpan":
                continue
            eid = str(ent["entity_id"])
            start_y = ent.get("active_start_year")
            end_y = ent.get("active_end_year")
            names = [str(ent["canonical_name"])] + [str(a) for a in (ent.get("aliases") or [])]
            seen_norm: set[str] = set()
            for surf in names:
                s_clean = surf.strip()
                norm = normalize_surface(s_clean)
                if not norm or norm in seen_norm:
                    continue
                seen_norm.add(norm)
                words = norm.split()
                # Chỉ giữ cụm đa âm tiết (>= 2 từ, >= 5 ký tự) và không nằm trong danh xưng/danh từ chung mơ hồ
                if len(words) < 2 or len(s_clean) < 5:
                    continue
                if norm in AMBIGUOUS_TITLES or is_ambiguous_surface(s_clean):
                    continue
                low = s_clean.lower()
                surface_types.setdefault(low, set()).add(etype)
                candidates.append({
                    "surface": s_clean,
                    "surface_lower": low,
                    "norm": norm,
                    "entity_id": eid,
                    "entity_type": etype,
                    "active_start_year": start_y,
                    "active_end_year": end_y,
                })

        # Loại bỏ các surface trùng chữ nhưng thuộc nhiều entity_type khác nhau để tránh bắt nhầm
        unambiguous = [
            c for c in candidates if len(surface_types.get(c["surface_lower"], ())) == 1
        ]
        # Khử trùng theo surface_lower và ưu tiên chuỗi dài nhất trước (longest-match)
        dedup: dict[str, dict[str, Any]] = {}
        for item in unambiguous:
            dedup.setdefault(item["surface_lower"], item)
        self._verified_surface_index = sorted(
            dedup.values(), key=lambda x: len(x["surface"]), reverse=True
        )

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        if self.use_static_seed and self.kb_path.exists():
            self._static_kb = json.loads(self.kb_path.read_text(encoding="utf-8"))
            self._kb = [dict(e) for e in self._static_kb]
        else:
            self._static_kb = []
            self._kb = []
        self._rebuild_idf()
        self._rebuild_surface_index(self._kb)
        self._loaded = True

    def load_from_records(
        self,
        db_entities: Sequence[Mapping[str, Any]],
        db_relations: Sequence[Mapping[str, Any]] = (),
        *,
        keep_static_seed: bool | None = None,
    ) -> dict[str, int]:
        """Nạp trực tiếp tập thực thể/quan hệ VERIFIED (dùng chung cho PostgreSQL thật & unittest)."""
        self._ensure_loaded()
        keep_seed = self.use_static_seed if keep_static_seed is None else keep_static_seed

        merged_entries: list[dict[str, Any]] = []
        surface_to_entry: dict[tuple[str, str], dict[str, Any]] = {}
        id_to_entry: dict[str, dict[str, Any]] = {}

        def _register_entry_surfaces(ent_obj: dict[str, Any]) -> None:
            et = str(ent_obj["entity_type"])
            cn_norm = normalize_surface(str(ent_obj["canonical_name"]))
            if cn_norm:
                surface_to_entry.setdefault((et, cn_norm), ent_obj)
            for al_s in ent_obj.get("aliases") or []:
                al_norm = normalize_surface(str(al_s))
                if al_norm and not is_ambiguous_surface(str(al_s)):
                    surface_to_entry.setdefault((et, al_norm), ent_obj)

        if keep_seed:
            for item in self._static_kb:
                entry = {
                    **item,
                    "aliases": list(item.get("aliases") or []),
                    "neighbors": list(item.get("neighbors") or []),
                }
                merged_entries.append(entry)
                _register_entry_surfaces(entry)
                id_to_entry[str(entry["entity_id"])] = entry

        alias_count = 0
        for row in db_entities:
            eid = str(row["entity_id"])
            etype = str(row["entity_type"])
            cname = str(row["canonical_name"])
            aliases = [str(a) for a in (row.get("aliases") or []) if a and str(a) != cname]
            alias_count += len(aliases)

            existing = surface_to_entry.get((etype, normalize_surface(cname)))
            if existing is None:
                for al in aliases:
                    al_n = normalize_surface(al)
                    if al_n and not is_ambiguous_surface(al):
                        cand_ex = surface_to_entry.get((etype, al_n))
                        if cand_ex is not None:
                            existing = cand_ex
                            break

            if existing is not None:
                seen_a = {normalize_surface(existing["canonical_name"])} | {
                    normalize_surface(a) for a in existing.get("aliases", [])
                }
                for al in [cname, *aliases]:
                    if normalize_surface(al) not in seen_a:
                        existing["aliases"].append(al)
                        seen_a.add(normalize_surface(al))
                if existing.get("active_start_year") is None and row.get("active_start_year") is not None:
                    existing["active_start_year"] = row["active_start_year"]
                if existing.get("active_end_year") is None and row.get("active_end_year") is not None:
                    existing["active_end_year"] = row["active_end_year"]
                _register_entry_surfaces(existing)
                id_to_entry[eid] = existing
            else:
                entry = {
                    "entity_id": eid,
                    "entity_type": etype,
                    "canonical_name": cname,
                    "active_start_year": row.get("active_start_year"),
                    "active_end_year": row.get("active_end_year"),
                    "aliases": aliases,
                    "neighbors": [],
                    "context_text": str(row.get("context_text") or ""),
                }
                merged_entries.append(entry)
                _register_entry_surfaces(entry)
                id_to_entry[eid] = entry

        priors: dict[tuple[str, str], set[str]] = {}
        verified_rel_samples: list[dict[str, Any]] = []
        rel_count = 0
        for rel in db_relations:
            hid = str(rel["head_id"])
            tid = str(rel["tail_id"])
            h_ent = id_to_entry.get(hid)
            t_ent = id_to_entry.get(tid)
            if h_ent is None or t_ent is None:
                continue
            rel_count += 1
            if tid not in h_ent["neighbors"]:
                h_ent["neighbors"].append(tid)
            if hid not in t_ent["neighbors"]:
                t_ent["neighbors"].append(hid)
            quote = str(rel.get("quote") or "").strip()
            if quote and len(h_ent.get("context_text", "")) < 400:
                h_ent["context_text"] = (h_ent.get("context_text", "") + " " + quote).strip()
            if quote and len(t_ent.get("context_text", "")) < 400:
                t_ent["context_text"] = (t_ent.get("context_text", "") + " " + quote).strip()

            lbl = format_re_label(dict(rel))
            verified_rel_samples.append({
                "head_id": str(h_ent["entity_id"]),
                "head_name": str(h_ent["canonical_name"]),
                "head_type": str(h_ent["entity_type"]),
                "relation_type": lbl,
                "tail_id": str(t_ent["entity_id"]),
                "tail_name": str(t_ent["canonical_name"]),
                "tail_type": str(t_ent["entity_type"]),
                "quote": quote[:160],
            })
            h_surfaces = {normalize_surface(h_ent["canonical_name"])} | {
                normalize_surface(a) for a in h_ent.get("aliases", [])
            }
            t_surfaces = {normalize_surface(t_ent["canonical_name"])} | {
                normalize_surface(a) for a in t_ent.get("aliases", [])
            }
            for hs in h_surfaces:
                for ts in t_surfaces:
                    if hs and ts:
                        priors.setdefault((hs, ts), set()).add(lbl)

        self._kb = list(merged_entries)
        self._kb_by_id = {str(e["entity_id"]): e for e in self._kb}
        self._verified_relation_priors = priors
        self._verified_relations_list = verified_rel_samples
        self._rebuild_idf()
        self._rebuild_surface_index(self._kb)
        return {
            "db_verified_entities": len(db_entities),
            "db_verified_aliases": alias_count,
            "db_verified_relations": rel_count,
            "kb_total_entities": len(self._kb),
            "surface_patterns": len(self._verified_surface_index),
            "relation_prior_pairs": len(priors),
        }

    def sync_from_postgres(
        self,
        conn: Any = None,
        *,
        keep_static_seed: bool | None = None,
    ) -> dict[str, int]:
        """Đồng bộ trực tiếp các thực thể, bí danh và quan hệ VERIFIED từ PostgreSQL trước mỗi batch."""
        from api.db import postgres

        def _fetch(c: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
            ent_rows = c.execute(
                """
                SELECT entity_id, entity_type, canonical_name, active_start_year, active_end_year
                FROM dim_entities
                WHERE merged_into_id IS NULL AND verification_status = 'VERIFIED'
                ORDER BY entity_id
                """
            ).fetchall()
            alias_rows = c.execute(
                """
                SELECT ea.entity_id, ea.alias_name, ea.is_ambiguous
                FROM entity_aliases ea
                JOIN dim_entities d ON d.entity_id = ea.entity_id
                WHERE d.merged_into_id IS NULL
                  AND d.verification_status = 'VERIFIED'
                  AND NOT COALESCE(ea.is_ambiguous, FALSE)
                """
            ).fetchall()
            rel_rows = c.execute(
                """
                SELECT r.head_id, r.relation_type, r.tail_id, r.role, r.place_role, r.quote
                FROM entity_relations r
                JOIN dim_entities h ON h.entity_id = r.head_id
                JOIN dim_entities t ON t.entity_id = r.tail_id
                WHERE h.merged_into_id IS NULL AND h.verification_status = 'VERIFIED'
                  AND t.merged_into_id IS NULL AND t.verification_status = 'VERIFIED'
                """
            ).fetchall()

            aliases_by_id: dict[str, list[str]] = {}
            for a in alias_rows:
                aliases_by_id.setdefault(str(a["entity_id"]), []).append(str(a["alias_name"]))

            entities_out = [
                {
                    "entity_id": r["entity_id"],
                    "entity_type": r["entity_type"],
                    "canonical_name": r["canonical_name"],
                    "active_start_year": r["active_start_year"],
                    "active_end_year": r["active_end_year"],
                    "aliases": aliases_by_id.get(str(r["entity_id"]), []),
                }
                for r in ent_rows
            ]
            return entities_out, [dict(r) for r in rel_rows]

        if conn is not None:
            ents, rels = _fetch(conn)
        else:
            with postgres() as pg_conn:
                ents, rels = _fetch(pg_conn)
        return self.load_from_records(ents, rels, keep_static_seed=keep_static_seed)

    def recover_missed_verified_entities(
        self,
        text: str,
        existing_entities: Sequence[Mapping[str, Any]],
        *,
        context_year: int | None = None,
        recovered_confidence: float = 0.80,
    ) -> list[dict[str, Any]]:
        """Khôi phục các thực thể VERIFIED đa âm tiết bị mô hình NER bỏ sót trong văn bản."""
        self._ensure_loaded()
        if not self._verified_surface_index or not text:
            return []

        occupied: list[tuple[int, int]] = [
            (int(e["start"]), int(e["end"])) for e in existing_entities
        ]
        text_low = text.lower()
        recovered: list[dict[str, Any]] = []
        seq_idx = 1

        for pat in self._verified_surface_index:
            start_y = pat.get("active_start_year")
            end_y = pat.get("active_end_year")
            if context_year is not None:
                if isinstance(start_y, int) and context_year < start_y - 15:
                    continue
                if isinstance(end_y, int) and context_year > end_y + 60:
                    continue

            needle = pat["surface_lower"]
            n_len = len(needle)
            pos = 0
            while True:
                idx = text_low.find(needle, pos)
                if idx == -1:
                    break
                end = idx + n_len
                pos = idx + 1
                if not _is_word_boundary_match(text, idx, end):
                    continue
                if any(not (end <= s or idx >= e) for s, e in occupied):
                    continue
                occupied.append((idx, end))
                quote = text[idx:end]
                recovered.append({
                    "local_id": f"db_e{seq_idx}",
                    "entity_type": pat["entity_type"],
                    "canonical_name": quote,
                    "start": idx,
                    "end": end,
                    "confidence": recovered_confidence,
                    "db_recovered": True,
                })
                seq_idx += 1

        return recovered

    def resolve_entities(
        self,
        text: str,
        entities: Sequence[Mapping[str, Any]],
        *,
        context_year: int | None = None,
    ) -> tuple[set[str], dict[str, list[str]], list[dict[str, Any]]]:
        self._ensure_loaded()
        kb_matched_ids: set[str] = set()
        entity_flags: dict[str, list[str]] = {}
        g5_records: list[dict[str, Any]] = []

        for ent in entities:
            eid = str(ent["local_id"])
            etype = str(ent["entity_type"])
            name = str(ent["canonical_name"])
            norm_mention = normalize_surface(name)
            same_type = [c for c in self._kb if c.get("entity_type") == etype]

            # Ưu tiên khớp chính xác (exact canonical/alias không mơ hồ, không xung đột niên đại)
            # để tránh Margin Gate báo cờ giả khi DB tích lũy nhiều bản ghi gần nhau
            exact_hits: list[dict[str, Any]] = []
            if norm_mention and not is_ambiguous_surface(name):
                for cand in same_type:
                    c_norms = {normalize_surface(str(cand.get("canonical_name") or ""))} | {
                        normalize_surface(str(a)) for a in (cand.get("aliases") or [])
                    }
                    if norm_mention in c_norms:
                        sy = cand.get("active_start_year")
                        ey = cand.get("active_end_year")
                        if context_year is not None:
                            if isinstance(sy, int) and context_year < sy - 15:
                                continue
                            if isinstance(ey, int) and context_year > ey + 60:
                                continue
                        exact_hits.append(cand)

            if len(exact_hits) >= 1:
                # Ưu tiên bản ghi giàu ngữ cảnh/alias nhất nếu có nhiều bản ghi cùng tên chuẩn không xung đột niên đại
                hit = max(
                    exact_hits,
                    key=lambda c: (len(c.get("aliases") or []), len(c.get("neighbors") or [])),
                )
                kb_matched_ids.add(eid)
                g5_records.append({
                    "local_id": eid,
                    "mention": name,
                    "entity_type": etype,
                    "decision": "AUTO_LINK",
                    "best_candidate_id": hit.get("entity_id"),
                    "best_candidate_name": hit.get("canonical_name"),
                    "score": 1.0,
                    "flags": [],
                })
                continue

            dec = score_candidates_g2(
                mention_name=name,
                entity_type=etype,
                candidates=same_type,
                context_year=context_year,
                mention_context=text,
                idf_map=self._idf_map,
                use_g5=True,
            )
            decision = str(dec.get("decision") or "CREATE_NEW")
            flags: list[str] = []
            if decision == "AUTO_LINK":
                kb_matched_ids.add(eid)
            elif decision in {"FLAGGED", "CONFLICT"}:
                reason = str(dec.get("reason") or "").lower()
                if "temporal" in reason or "niên đại" in reason:
                    flags.append("temporal_veto")
                elif is_ambiguous_surface(name) or norm_mention in AMBIGUOUS_TITLES or len(norm_mention.split()) < 2:
                    flags.append("ambiguous_title")
                else:
                    # Cờ mềm: cụm đa âm tiết rõ ràng chỉ bị cận điểm Margin Gate trong DB lớn
                    flags.append("near_margin_alias")
            if flags:
                entity_flags[eid] = flags

            g5_records.append({
                "local_id": eid,
                "mention": name,
                "entity_type": etype,
                "decision": decision,
                "best_candidate_id": dec.get("best_candidate_id"),
                "best_candidate_name": dec.get("best_candidate_name"),
                "score": dec.get("best_score"),
                "flags": flags,
            })

        return kb_matched_ids, entity_flags, g5_records

    def retrieve_reference_context(
        self,
        entities: Sequence[Mapping[str, Any]],
        g5_records: Sequence[Mapping[str, Any]],
        *,
        max_entities: int = 12,
        max_relations: int = 10,
    ) -> dict[str, Any]:
        """Truy xuất tập mẫu VERIFIED liên quan từ DB để đưa vào LLM Arbiter làm chuẩn đối chiếu."""
        self._ensure_loaded()
        if not self._kb_by_id:
            self._kb_by_id = {str(e["entity_id"]): e for e in self._kb}

        matched_kb_ids: list[str] = []
        seen_ids: set[str] = set()
        mention_norms = {
            normalize_surface(str(e.get("canonical_name") or ""))
            for e in entities
            if e.get("canonical_name")
        }

        for rec in g5_records:
            cid = rec.get("best_candidate_id")
            score = float(rec.get("score") or 0.0)
            if cid and score >= 0.60 and str(cid) in self._kb_by_id and str(cid) not in seen_ids:
                matched_kb_ids.append(str(cid))
                seen_ids.add(str(cid))

        # Bổ sung các thực thể DB khớp tên chuẩn ở loại khác (giúp Arbiter phát hiện và FIX lỗi nhầm entity_type!)
        for cand in self._kb:
            if len(matched_kb_ids) >= max_entities:
                break
            cid = str(cand["entity_id"])
            if cid in seen_ids:
                continue
            c_norms = {normalize_surface(str(cand.get("canonical_name") or ""))} | {
                normalize_surface(str(a)) for a in (cand.get("aliases") or [])
            }
            if c_norms & mention_norms:
                matched_kb_ids.append(cid)
                seen_ids.add(cid)

        ref_entities: list[dict[str, Any]] = []
        for cid in matched_kb_ids[:max_entities]:
            entry = self._kb_by_id[cid]
            ref_entities.append({
                "entity_id": cid,
                "entity_type": entry["entity_type"],
                "canonical_name": entry["canonical_name"],
                "aliases": list(entry.get("aliases") or [])[:5],
                "active_start_year": entry.get("active_start_year"),
                "active_end_year": entry.get("active_end_year"),
                "sample_context": str(entry.get("context_text") or "")[:140],
            })

        matched_id_set = set(matched_kb_ids[:max_entities])
        ref_relations: list[dict[str, Any]] = []
        for rel in self._verified_relations_list:
            if len(ref_relations) >= max_relations:
                break
            if rel["head_id"] in matched_id_set or rel["tail_id"] in matched_id_set:
                # Ưu tiên mạnh các quan hệ có cả 2 đầu liên quan, sau đó tới quan hệ 1 đầu liên quan
                if rel["head_id"] in matched_id_set and rel["tail_id"] in matched_id_set:
                    ref_relations.insert(0, {
                        "head": f"{rel['head_name']} ({rel['head_type']})",
                        "relation_type": rel["relation_type"],
                        "tail": f"{rel['tail_name']} ({rel['tail_type']})",
                        "quote": rel["quote"],
                    })
                else:
                    ref_relations.append({
                        "head": f"{rel['head_name']} ({rel['head_type']})",
                        "relation_type": rel["relation_type"],
                        "tail": f"{rel['tail_name']} ({rel['tail_type']})",
                        "quote": rel["quote"],
                    })

        return {
            "reference_entities": ref_entities,
            "reference_relations": ref_relations[:max_relations],
        }


def _extract_context_year(text: str, norm_result: Mapping[str, Any]) -> int | None:
    for span in norm_result.get("time_spans") or []:
        if isinstance(span, Mapping):
            yr = span.get("solar_year") or span.get("start_year")
            if isinstance(yr, int):
                return yr
    match = re.search(r"\b(9\d{2}|1[0-9]{3})\b", text)
    return int(match.group(1)) if match else None


def _build_cited_extraction_payload(
    text: str,
    entities: Sequence[Mapping[str, Any]],
    relations: Sequence[Mapping[str, Any]],
    *,
    verification_status: str,
) -> dict[str, Any]:
    """Chuyển danh sách thực thể/quan hệ phẳng sang payload chuẩn schema ExtractionResult để nạp DB."""
    cited_entities: list[dict[str, Any]] = []
    valid_ids: set[str] = set()
    for ent in entities:
        eid = str(ent["local_id"])
        s, e = int(ent["start"]), int(ent["end"])
        quote = text[s:e]
        valid_ids.add(eid)
        cited_entities.append({
            "local_id": eid,
            "entity_type": str(ent["entity_type"]),
            "canonical_name": {"value": quote, "quote": quote, "start": s, "end": e},
            "verification_status": verification_status,
            "confidence_score": float(ent.get("confidence", 0.0)),
            "aliases": [{
                "alias_name": quote,
                "alias_type": "canonical",
                "quote": quote,
                "start": s,
                "end": e,
            }],
        })

    cited_relations: list[dict[str, Any]] = []
    for rel in relations:
        h_id = str(rel["head_local_id"])
        t_id = str(rel["tail_local_id"])
        if h_id not in valid_ids or t_id not in valid_ids:
            continue
        row: dict[str, Any] = {
            "head_local_id": h_id,
            "relation_type": str(rel["relation_type"]),
            "tail_local_id": t_id,
            "quote": str(rel["quote"]),
            "start": int(rel["start"]),
            "end": int(rel["end"]),
        }
        for opt in ("role", "place_role", "title", "official_rank"):
            if rel.get(opt):
                row[opt] = rel[opt]
        cited_relations.append(row)

    return {"entities": cited_entities, "relations": cited_relations}


VALID_ENTITY_TYPES: frozenset[str] = frozenset(e.value for e in EntityType)

_BOUNDED_ADD_GENERIC_SURFACES: frozenset[str] = frozenset({
    "vua", "nha vua", "hoang de", "quan", "quan ta", "nguoi", "ho",
    "noi", "be toi", "cac be toi", "quan quan", "quan linh", "thai hau",
    "triều đình", "trieu dinh", "nhan dan", "dan", "quan giac", "giac",
})


@dataclass(frozen=True)
class BoundedAddConfig:
    """Cấu hình kích hoạt Selective Bounded-ADD (F1_ver4) — mặc định tắt để bảo toàn F1_ver3 Verify-Only."""

    enabled: bool = False
    min_hitl_ratio: float = 0.20
    min_hitl_count: int = 2
    max_entities_per_500_chars: float = 4.5
    min_chars_for_density: int = 200
    max_sparse_entities: int = 4
    min_chars_for_sparse: int = 150
    max_add_entities: int = 6
    max_add_relations: int = 6


def evaluate_bounded_add_trigger(
    text: str,
    plan: ItemRoutingPlan,
    cfg: BoundedAddConfig | None,
) -> dict[str, Any]:
    """Đánh giá xem chunk hiện tại có rơi vào nhóm HITL cao hoặc mật độ thực thể thấp bất thường không."""
    n_fast = len(plan.fast_path_entities)
    n_arb = len(plan.arbiter_entities)
    n_hitl = len(plan.hitl_entities)
    total_e = n_fast + n_arb + n_hitl
    text_len = len(text or "")
    hitl_ratio = round(n_hitl / total_e, 4) if total_e > 0 else 0.0
    density_per_500 = round((total_e / max(1, text_len)) * 500.0, 2)

    if cfg is None or not cfg.enabled:
        return {
            "enabled": False,
            "triggered": False,
            "reasons": [],
            "hitl_ratio": hitl_ratio,
            "hitl_entities": n_hitl,
            "total_routed_entities": total_e,
            "entity_density_per_500": density_per_500,
        }

    reasons: list[str] = []
    if total_e > 0 and n_hitl >= cfg.min_hitl_count and hitl_ratio >= cfg.min_hitl_ratio:
        reasons.append(f"high_hitl_ratio({n_hitl}/{total_e}={hitl_ratio:.0%}>={cfg.min_hitl_ratio:.0%})")
    if text_len >= cfg.min_chars_for_density and density_per_500 < cfg.max_entities_per_500_chars:
        reasons.append(f"low_entity_density({density_per_500:.2f}/500ch<{cfg.max_entities_per_500_chars})")
    if text_len >= cfg.min_chars_for_sparse and total_e <= cfg.max_sparse_entities:
        reasons.append(f"very_sparse_entities({total_e}<={cfg.max_sparse_entities} trong {text_len} ký tự)")

    return {
        "enabled": True,
        "triggered": bool(reasons),
        "reasons": reasons,
        "hitl_ratio": hitl_ratio,
        "hitl_entities": n_hitl,
        "total_routed_entities": total_e,
        "entity_density_per_500": density_per_500,
    }


def _span_iou(a_start: int, a_end: int, b_start: int, b_end: int) -> float:
    inter = max(0, min(a_end, b_end) - max(a_start, b_start))
    if inter <= 0:
        return 0.0
    union = max(a_end, b_end) - min(a_start, b_start)
    return inter / union if union > 0 else 0.0


def _find_closest_span(text: str, needle: str, anchor_start: int) -> tuple[int, int] | None:
    if not needle:
        return None
    best: tuple[int, int] | None = None
    best_dist = len(text) + 1
    pos = 0
    while True:
        idx = text.find(needle, pos)
        if idx == -1:
            break
        dist = abs(idx - anchor_start)
        if dist < best_dist:
            best_dist = dist
            best = (idx, idx + len(needle))
        pos = idx + 1
    return best


def _is_schema_valid_relation(
    text: str,
    rel: Mapping[str, Any],
    ent_type_by_id: Mapping[str, str],
) -> tuple[bool, str]:
    h_id = str(rel.get("head_local_id") or "")
    t_id = str(rel.get("tail_local_id") or "")
    rtype = str(rel.get("relation_type") or "")
    if not h_id or not t_id or h_id == t_id:
        return False, "self_loop_or_missing_endpoint"
    h_type = ent_type_by_id.get(h_id)
    t_type = ent_type_by_id.get(t_id)
    if h_type is None or t_type is None:
        return False, "endpoint_not_verified"
    if rtype not in RELATION_PAIRS:
        return False, f"unknown_relation_type:{rtype}"
    if (h_type, t_type) not in RELATION_PAIRS[rtype]:
        return False, f"invalid_pair:{rtype}({h_type}->{t_type})"
    role = rel.get("role")
    place_role = rel.get("place_role")
    if rtype == "FAMILY_RELATION" and role not in FAMILY_ROLES:
        return False, f"missing_or_invalid_family_role:{role}"
    if rtype != "FAMILY_RELATION" and role is not None:
        return False, "unexpected_family_role"
    if rtype == "RESIDED_AT" and place_role not in PLACE_ROLES:
        return False, f"missing_or_invalid_place_role:{place_role}"
    if rtype != "RESIDED_AT" and place_role is not None:
        return False, "unexpected_place_role"
    try:
        s, e = int(rel["start"]), int(rel["end"])
        quote = str(rel.get("quote") or "")
        if not (0 <= s < e <= len(text)) or text[s:e] != quote:
            return False, "quote_offset_mismatch"
        check_relation(rtype, h_type, t_type, role, place_role)
    except Exception as exc:  # noqa: BLE001
        return False, str(exc)
    return True, ""


class Flow1IngestionPipeline:
    """Điều phối khép kín Luồng 1: Normalize -> Extract -> G5 -> 3-Branch Gate -> DB-Verify Arbiter -> Staging/DB."""

    def __init__(
        self,
        *,
        extractor: ItemExtractor | None = None,
        kb: G5KnowledgeBase | None = None,
        arbiter_config: ArbiterConfig | None = None,
        use_db_prior: bool = False,
        use_db_verify: bool = True,
        bounded_add_config: BoundedAddConfig | None = None,
    ) -> None:
        self.extractor = extractor or PhobertV10ALExtractor()
        self.kb = kb or G5KnowledgeBase()
        self.arbiter_config = arbiter_config
        self.use_db_prior = use_db_prior
        self.use_db_verify = use_db_verify
        self.bounded_add_config = bounded_add_config or BoundedAddConfig(enabled=False)
        self._extractor_lock = threading.Lock()

    def _apply_arbiter_verdicts(
        self,
        text: str,
        plan: ItemRoutingPlan,
        arbiter_resp: Mapping[str, Any],
        *,
        allow_bounded_add: bool = False,
        max_add_entities: int = 6,
        max_add_relations: int = 6,
    ) -> tuple[
        list[dict[str, Any]],
        list[dict[str, Any]],
        list[dict[str, Any]],
        list[dict[str, Any]],
        list[dict[str, Any]],
        dict[str, int],
    ]:
        verified_entities = [
            {**e, "verification_status": "VERIFIED", "verified_by": "fast_path"}
            for e in plan.fast_path_entities
        ]
        hitl_entities = [
            {**e, "verification_status": "FLAGGED", "verified_by": "hitl_low_conf"}
            for e in plan.hitl_entities
        ]
        rejected_items: list[dict[str, Any]] = [
            {"kind": "relation", "reason": (r.get("routing") or {}).get("reason", "layer0"), "item": r}
            for r in plan.rejected_relations
        ]

        stats = {
            "arbiter_accepted": 0,
            "arbiter_fixed": 0,
            "arbiter_rejected": 0,
            "arbiter_uncertain": 0,
            "arbiter_fix_quarantined": 0,
            "arbiter_added_entities": 0,
            "arbiter_added_relations": 0,
            "arbiter_add_quarantined": 0,
        }

        ent_verdicts = {
            str(d.get("local_id") or ""): d for d in (arbiter_resp.get("entity_decisions") or [])
        }
        for ent in plan.arbiter_entities:
            eid = str(ent["local_id"])
            dec = ent_verdicts.get(eid) or {"action": "UNCERTAIN", "reason": "Không có phản hồi Arbiter"}
            action = str(dec.get("action") or "UNCERTAIN").upper()
            reason = str(dec.get("reason") or "")
            if action == "ACCEPT":
                stats["arbiter_accepted"] += 1
                verified_entities.append({
                    **ent,
                    "verification_status": "VERIFIED",
                    "verified_by": "arbiter",
                    "arbiter_reason": reason,
                })
            elif action == "FIX" and isinstance(dec.get("fixed"), Mapping):
                fixed = dict(ent)
                patch = dec["fixed"]
                applied_any = False

                cand_type = str(patch.get("entity_type") or "").strip()
                if cand_type:
                    if cand_type in VALID_ENTITY_TYPES:
                        fixed["entity_type"] = cand_type
                        applied_any = True
                cand_name = patch.get("canonical_name")
                if isinstance(cand_name, str) and cand_name.strip():
                    span = _find_closest_span(text, cand_name.strip(), int(ent.get("start", 0)))
                    if span is not None:
                        fixed["canonical_name"] = text[span[0]:span[1]]
                        fixed["start"] = span[0]
                        fixed["end"] = span[1]
                        applied_any = True

                # Đảm bảo thực thể sau FIX luôn hợp lệ vị trí và kiểu trong schema
                s_chk, e_chk = int(fixed["start"]), int(fixed["end"])
                ent_ok = (
                    str(fixed.get("entity_type")) in VALID_ENTITY_TYPES
                    and 0 <= s_chk < e_chk <= len(text)
                    and text[s_chk:e_chk] == str(fixed.get("canonical_name"))
                )
                if ent_ok and applied_any:
                    stats["arbiter_fixed"] += 1
                    verified_entities.append({
                        **fixed,
                        "verification_status": "VERIFIED",
                        "verified_by": "arbiter_fixed",
                        "arbiter_reason": reason,
                    })
                elif ent_ok:
                    # Bản FIX không hợp lệ/rỗng nhưng bản gốc chuẩn schema -> giữ bản gốc hoặc chuyển HITL
                    stats["arbiter_fix_quarantined"] += 1
                    hitl_entities.append({
                        **ent,
                        "verification_status": "FLAGGED",
                        "verified_by": "schema_guard_quarantine",
                        "arbiter_reason": f"FIX thực thể không khớp schema: {reason}",
                    })
                else:
                    stats["arbiter_fix_quarantined"] += 1
                    hitl_entities.append({
                        **ent,
                        "verification_status": "FLAGGED",
                        "verified_by": "schema_guard_quarantine",
                        "arbiter_reason": f"FIX thực thể lệch biên: {reason}",
                    })
            elif action == "REJECT":
                stats["arbiter_rejected"] += 1
                rejected_items.append({"kind": "entity", "reason": reason, "item": ent})
            else:
                stats["arbiter_uncertain"] += 1
                hitl_entities.append({
                    **ent,
                    "verification_status": "FLAGGED",
                    "verified_by": "arbiter_uncertain",
                    "arbiter_reason": reason,
                })

        # Khử trùng lặp local_id và dựng bảng kiểu thực thể cuối cùng trước khi kiểm duyệt quan hệ
        dedup_entities: list[dict[str, Any]] = []
        ent_type_by_id: dict[str, str] = {}
        for ent in verified_entities:
            eid = str(ent["local_id"])
            if eid in ent_type_by_id:
                continue
            ent_type_by_id[eid] = str(ent["entity_type"])
            dedup_entities.append(ent)
        verified_entities = dedup_entities

        # F1_ver4 (Opt-in Selective Bounded-ADD): hậu kiểm nghiêm ngặt các thực thể bổ sung (verbatim + anti-generic + dedup)
        add_id_alias_map: dict[str, str] = {}
        if allow_bounded_add and max_add_entities > 0:
            next_add_idx = 1
            raw_added_ents = list(arbiter_resp.get("added_entities") or [])[:max_add_entities]
            for item in raw_added_ents:
                if not isinstance(item, Mapping):
                    continue
                etype = str(item.get("entity_type") or "").strip()
                cname = str(item.get("canonical_name") or "").strip()
                proposed_id = str(item.get("local_id") or "").strip()
                reason = str(item.get("reason") or "")
                if etype not in VALID_ENTITY_TYPES or not cname:
                    stats["arbiter_add_quarantined"] += 1
                    continue
                norm_c = normalize_surface(cname)
                if norm_c in _BOUNDED_ADD_GENERIC_SURFACES:
                    stats["arbiter_add_quarantined"] += 1
                    continue
                if etype == "Event" and len(cname.split()) <= 2:
                    stats["arbiter_add_quarantined"] += 1
                    continue
                span = _find_closest_span(text, cname, 0)
                if span is None:
                    stats["arbiter_add_quarantined"] += 1
                    continue
                s_new, e_new = span
                exact_name = text[s_new:e_new]
                # Chặn trùng lặp với thực thể đã VERIFIED (cùng loại & IoU >= 0.70)
                dup_target: str | None = None
                for ex in verified_entities:
                    if str(ex["entity_type"]) == etype and _span_iou(
                        int(ex["start"]), int(ex["end"]), s_new, e_new
                    ) >= 0.70:
                        dup_target = str(ex["local_id"])
                        break
                if dup_target is not None:
                    if proposed_id:
                        add_id_alias_map[proposed_id] = dup_target
                    continue
                while f"add_e{next_add_idx}" in ent_type_by_id:
                    next_add_idx += 1
                minted_id = f"add_e{next_add_idx}"
                next_add_idx += 1
                if proposed_id:
                    add_id_alias_map[proposed_id] = minted_id
                ent_type_by_id[minted_id] = etype
                verified_entities.append({
                    "local_id": minted_id,
                    "entity_type": etype,
                    "canonical_name": exact_name,
                    "start": s_new,
                    "end": e_new,
                    "confidence": 0.75,
                    "verification_status": "VERIFIED",
                    "verified_by": "arbiter_bounded_add",
                    "arbiter_reason": reason,
                })
                stats["arbiter_added_entities"] += 1
                # Gỡ khỏi hitl_entities nếu thực thể này vừa được cứu hộ thành công từ hàng đợi HITL
                hitl_entities = [
                    he for he in hitl_entities
                    if not (
                        str(he.get("entity_type")) == etype
                        and _span_iou(int(he.get("start", 0)), int(he.get("end", 0)), s_new, e_new) >= 0.70
                    )
                ]

        verified_ent_ids = set(ent_type_by_id.keys())

        candidate_verified_rels: list[dict[str, Any]] = [
            {**r, "verification_status": "VERIFIED", "verified_by": "fast_path"}
            for r in plan.fast_path_relations
            if str(r["head_local_id"]) in verified_ent_ids
            and str(r["tail_local_id"]) in verified_ent_ids
        ]
        hitl_relations = [
            {**r, "verification_status": "FLAGGED", "verified_by": "hitl_low_conf"}
            for r in plan.hitl_relations
        ]

        rel_verdicts = {
            int(d.get("index", -1)): d for d in (arbiter_resp.get("relation_decisions") or [])
        }
        for idx, rel in enumerate(plan.arbiter_relations):
            dec = rel_verdicts.get(idx) or {"action": "UNCERTAIN", "reason": "Không có phản hồi Arbiter"}
            action = str(dec.get("action") or "UNCERTAIN").upper()
            reason = str(dec.get("reason") or "")
            endpoints_ok = (
                str(rel["head_local_id"]) in verified_ent_ids
                and str(rel["tail_local_id"]) in verified_ent_ids
            )
            if action == "ACCEPT" and endpoints_ok:
                stats["arbiter_accepted"] += 1
                candidate_verified_rels.append({
                    **rel,
                    "verification_status": "VERIFIED",
                    "verified_by": "arbiter",
                    "arbiter_reason": reason,
                })
            elif action == "FIX" and isinstance(dec.get("fixed"), Mapping) and endpoints_ok:
                fixed = dict(rel)
                patch = dec["fixed"]
                new_rtype = str(patch.get("relation_type") or fixed.get("relation_type") or "").strip()
                if new_rtype:
                    fixed["relation_type"] = new_rtype
                # Chuẩn hóa thuộc tính bắt buộc theo relation_type mới
                if fixed["relation_type"] == "FAMILY_RELATION":
                    cand_role = str(patch.get("role") or fixed.get("role") or "").strip().upper()
                    fixed["role"] = cand_role if cand_role in FAMILY_ROLES else None
                    fixed.pop("place_role", None)
                elif fixed["relation_type"] == "RESIDED_AT":
                    cand_pr = str(patch.get("place_role") or fixed.get("place_role") or "").strip().upper()
                    fixed["place_role"] = cand_pr if cand_pr in PLACE_ROLES else None
                    fixed.pop("role", None)
                else:
                    fixed.pop("role", None)
                    fixed.pop("place_role", None)

                ok_rel, err_rel = _is_schema_valid_relation(text, fixed, ent_type_by_id)
                if ok_rel:
                    stats["arbiter_fixed"] += 1
                    candidate_verified_rels.append({
                        **fixed,
                        "verification_status": "VERIFIED",
                        "verified_by": "arbiter_fixed",
                        "arbiter_reason": reason,
                    })
                else:
                    stats["arbiter_fix_quarantined"] += 1
                    hitl_relations.append({
                        **rel,
                        "verification_status": "FLAGGED",
                        "verified_by": "schema_guard_quarantine",
                        "arbiter_reason": f"FIX quan hệ vi phạm schema ({err_rel}): {reason}",
                    })
            elif action == "REJECT":
                stats["arbiter_rejected"] += 1
                rejected_items.append({"kind": "relation", "reason": reason, "item": rel})
            else:
                stats["arbiter_uncertain"] += 1
                hitl_relations.append({
                    **rel,
                    "verification_status": "FLAGGED",
                    "verified_by": "arbiter_uncertain",
                    "arbiter_reason": reason,
                })

        # F1_ver4 (Opt-in Selective Bounded-ADD): hậu kiểm nghiêm ngặt các quan hệ bổ sung (28 loại + verbatim quote)
        if allow_bounded_add and max_add_relations > 0:
            ent_by_id_pre: dict[str, Mapping[str, Any]] = {str(e["local_id"]): e for e in verified_entities}
            raw_added_rels = list(arbiter_resp.get("added_relations") or [])[:max_add_relations]
            for item in raw_added_rels:
                if not isinstance(item, Mapping):
                    continue
                raw_hid = str(item.get("head_local_id") or "").strip()
                raw_tid = str(item.get("tail_local_id") or "").strip()
                hid = add_id_alias_map.get(raw_hid, raw_hid)
                tid = add_id_alias_map.get(raw_tid, raw_tid)
                rtype = str(item.get("relation_type") or "").strip()
                quote = str(item.get("quote") or "").strip()
                reason = str(item.get("reason") or "")
                he_obj = ent_by_id_pre.get(hid)
                te_obj = ent_by_id_pre.get(tid)
                if he_obj is None or te_obj is None or hid == tid or not quote:
                    stats["arbiter_add_quarantined"] += 1
                    continue
                anchor = min(int(he_obj["start"]), int(te_obj["start"]))
                q_span = _find_closest_span(text, quote, anchor)
                if q_span is None:
                    stats["arbiter_add_quarantined"] += 1
                    continue
                cand_rel: dict[str, Any] = {
                    "head_local_id": hid,
                    "relation_type": rtype,
                    "tail_local_id": tid,
                    "quote": text[q_span[0]:q_span[1]],
                    "start": q_span[0],
                    "end": q_span[1],
                    "confidence": 0.75,
                    "verification_status": "VERIFIED",
                    "verified_by": "arbiter_bounded_add",
                    "arbiter_reason": reason,
                }
                if rtype == "FAMILY_RELATION":
                    c_role = str(item.get("role") or "").strip().upper()
                    cand_rel["role"] = c_role if c_role in FAMILY_ROLES else None
                elif rtype == "RESIDED_AT":
                    c_pr = str(item.get("place_role") or "").strip().upper()
                    cand_rel["place_role"] = c_pr if c_pr in PLACE_ROLES else None
                ok_add, err_add = _is_schema_valid_relation(text, cand_rel, ent_type_by_id)
                if ok_add:
                    candidate_verified_rels.append(cand_rel)
                    stats["arbiter_added_relations"] += 1
                else:
                    stats["arbiter_add_quarantined"] += 1
                    hitl_relations.append({
                        **cand_rel,
                        "verification_status": "FLAGGED",
                        "verified_by": "bounded_add_quarantine",
                        "arbiter_reason": f"Bounded-ADD quan hệ vi phạm schema ({err_add}): {reason}",
                    })

        # Hậu kiểm nhất quán toàn bộ tập quan hệ VERIFIED với bảng entity_type cuối cùng (sau khi áp entity FIX)
        # F1_ver3: tự neo lại (re-anchor) span/quote của quan hệ nếu đầu thực thể vừa được FIX mở rộng/thu hẹp biên!
        ent_by_id_final: dict[str, Mapping[str, Any]] = {str(e["local_id"]): e for e in verified_entities}
        verified_relations: list[dict[str, Any]] = []
        seen_rel_keys: set[tuple[str, str, str, str, str]] = set()
        for rel in candidate_verified_rels:
            he_f = ent_by_id_final.get(str(rel.get("head_local_id") or ""))
            te_f = ent_by_id_final.get(str(rel.get("tail_local_id") or ""))
            if he_f is not None and te_f is not None:
                s_cur, e_cur = int(rel.get("start", 0)), int(rel.get("end", 0))
                q_cur = str(rel.get("quote") or "")
                if not (0 <= s_cur < e_cur <= len(text) and text[s_cur:e_cur] == q_cur and q_cur):
                    ns = min(int(he_f["start"]), int(te_f["start"]))
                    ne = max(int(he_f["end"]), int(te_f["end"]))
                    if 0 <= ns < ne <= len(text):
                        rel = {**rel, "start": ns, "end": ne, "quote": text[ns:ne]}
            ok_rel, err_rel = _is_schema_valid_relation(text, rel, ent_type_by_id)
            if not ok_rel:
                stats["arbiter_fix_quarantined"] += 1
                hitl_relations.append({
                    **rel,
                    "verification_status": "FLAGGED",
                    "verified_by": "schema_guard_quarantine",
                    "arbiter_reason": f"Quan hệ mất nhất quán sau FIX thực thể ({err_rel})",
                })
                continue
            rkey = (
                str(rel["head_local_id"]),
                str(rel["relation_type"]),
                str(rel["tail_local_id"]),
                str(rel.get("role") or ""),
                str(rel.get("place_role") or ""),
            )
            if rkey in seen_rel_keys:
                continue
            seen_rel_keys.add(rkey)
            verified_relations.append(rel)

        return (
            verified_entities,
            verified_relations,
            hitl_entities,
            hitl_relations,
            rejected_items,
            stats,
        )

    def process_chunk(
        self,
        text: str,
        *,
        chunk_id: str = "chunk_0001",
        source_title: str = "",
        citation: Mapping[str, Any] | None = None,
        a_ref: float | None = None,
        run_arbiter: bool = True,
        persist_db: bool = False,
        use_db_prior: bool | None = None,
        use_db_verify: bool | None = None,
        bounded_add_config: BoundedAddConfig | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        norm = normalize_text(text)
        context_year = _extract_context_year(text, norm)
        enable_db_prior = self.use_db_prior if use_db_prior is None else use_db_prior
        enable_db_verify = self.use_db_verify if use_db_verify is None else use_db_verify

        with self._extractor_lock:
            raw = self.extractor.extract_items(text)
            cand_entities = list(raw.entities)
            cand_relations = list(raw.relations)
            db_recovered_count = 0

            if enable_db_prior:
                recovered = self.kb.recover_missed_verified_entities(
                    text, cand_entities, context_year=context_year
                )
                db_recovered_count = len(recovered)
                merged_entities = cand_entities + recovered
                scorer = getattr(self.extractor, "score_relations_for_entities", None)
                if callable(scorer) and (recovered or self.kb.relation_priors):
                    cand_entities, cand_relations = scorer(
                        text,
                        merged_entities,
                        relation_priors=self.kb.relation_priors,
                    )
                else:
                    cand_entities = merged_entities

        kb_matched_ids, entity_flags, g5_records = self.kb.resolve_entities(
            text, cand_entities, context_year=context_year
        )

        # F1_ver3: Khớp quan hệ với Rolling KB VERIFIED (KB-Anchored Relation Fast-Path)
        cand_ent_map = {str(e["local_id"]): e for e in cand_entities}
        kb_matched_rel_indices: set[int] = set()
        priors_map = self.kb.relation_priors
        if priors_map:
            for idx, rel in enumerate(cand_relations):
                he = cand_ent_map.get(str(rel.get("head_local_id") or ""))
                te = cand_ent_map.get(str(rel.get("tail_local_id") or ""))
                if he is None or te is None:
                    continue
                hn = normalize_surface(str(he.get("canonical_name") or ""))
                tn = normalize_surface(str(te.get("canonical_name") or ""))
                lbl = format_re_label(dict(rel))
                if lbl in priors_map.get((hn, tn), ()):
                    kb_matched_rel_indices.add(idx)

        # Gắn cờ mức chunk (zero_anaphora / abstract_relation) cho quan hệ trừu tượng nếu có
        relation_flags: dict[int, list[str]] = {}
        for idx, rel in enumerate(cand_relations):
            rflags = collect_hard_flags(text, [str(rel.get("relation_type") or "")])
            if rflags:
                relation_flags[idx] = rflags

        plan = route_extraction_items(
            cand_entities,
            cand_relations,
            kb_matched_ids=kb_matched_ids,
            kb_matched_relation_indices=kb_matched_rel_indices,
            entity_flags=entity_flags,
            relation_flags=relation_flags,
        )

        active_badd_cfg = bounded_add_config if bounded_add_config is not None else self.bounded_add_config
        badd_eval = evaluate_bounded_add_trigger(text, plan, active_badd_cfg)
        allow_bounded_add = bool(badd_eval["triggered"])

        arbiter_resp: dict[str, Any] = {
            "provider": "skipped",
            "model": "",
            "entity_decisions": [],
            "relation_decisions": [],
            "added_entities": [],
            "added_relations": [],
        }
        db_ref_ctx: dict[str, Any] | None = None
        arbiter_called = False
        arbiter_error_msg = ""
        if run_arbiter and (plan.needs_arbiter or allow_bounded_add):
            arbiter_called = True
            if enable_db_verify:
                db_ref_ctx = self.kb.retrieve_reference_context(cand_entities, g5_records)
            try:
                arbiter_resp = verify_candidates(
                    text,
                    plan.fast_path_entities,
                    plan.arbiter_entities,
                    plan.arbiter_relations,
                    config=self.arbiter_config,
                    db_reference=db_ref_ctx,
                    allow_bounded_add=allow_bounded_add,
                    hitl_entities=plan.hitl_entities if allow_bounded_add else None,
                    bounded_add_reason="; ".join(badd_eval["reasons"]),
                    max_add_entities=active_badd_cfg.max_add_entities,
                    max_add_relations=active_badd_cfg.max_add_relations,
                )
            except ArbiterError as exc:
                arbiter_error_msg = exc.message
                arbiter_resp = {
                    "provider": "error_fallback_hitl",
                    "model": "",
                    "entity_decisions": [],
                    "relation_decisions": [],
                    "added_entities": [],
                    "added_relations": [],
                }

        (
            verified_entities,
            verified_relations,
            hitl_entities,
            hitl_relations,
            rejected_items,
            arbiter_stats,
        ) = self._apply_arbiter_verdicts(
            text,
            plan,
            arbiter_resp,
            allow_bounded_add=allow_bounded_add,
            max_add_entities=active_badd_cfg.max_add_entities,
            max_add_relations=active_badd_cfg.max_add_relations,
        )

        # Kiểm chứng 100% Schema Conformance trước khi ghi Staging / DB
        schema_errors = check_case({
            "case_id": chunk_id,
            "text": text,
            "entities": [
                {
                    "local_id": e["local_id"],
                    "entity_type": e["entity_type"],
                    "canonical_name": e["canonical_name"],
                    "start": e["start"],
                    "end": e["end"],
                }
                for e in verified_entities
            ],
            "relations": [
                {
                    "head_local_id": r["head_local_id"],
                    "relation_type": r["relation_type"],
                    "tail_local_id": r["tail_local_id"],
                    "quote": r["quote"],
                    "start": r["start"],
                    "end": r["end"],
                    **{k: r[k] for k in ("role", "place_role", "title", "official_rank") if r.get(k)},
                }
                for r in verified_relations
            ],
        })

        db_result: dict[str, Any] | None = None
        if persist_db and not schema_errors and verified_entities:
            from schema.extract import ExtractionResult
            from services.ingest_service import ingest_extraction

            cited_payload = _build_cited_extraction_payload(
                text, verified_entities, verified_relations, verification_status="VERIFIED"
            )
            ext_model = ExtractionResult.model_validate(cited_payload)
            ing = ingest_extraction(
                ext_model,
                chunk_id=chunk_id,
                context_year=context_year,
                context_text=text,
                flush_neo4j=True,
                before_commit=lambda cur, _l2id: _ensure_raw_document_in_tx(
                    cur, chunk_id=chunk_id, source_title=source_title, text=text
                ),
            )
            db_result = dict(ing)

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
        g5_auto_cnt = sum(1 for g in g5_records if g.get("decision") == "AUTO_LINK")
        g5_flag_cnt = sum(1 for g in g5_records if g.get("decision") in {"FLAGGED", "CONFLICT"})
        return {
            "chunk_id": chunk_id,
            "source_title": source_title,
            "citation": dict(citation or {}),
            "a_ref": a_ref,
            "context_year": context_year,
            "text": text,
            "db_recovered_entities": db_recovered_count,
            "g5_auto_linked_entities": g5_auto_cnt,
            "g5_flagged_entities": g5_flag_cnt,
            "db_verify_enabled": enable_db_verify,
            "db_ref_entities_count": len((db_ref_ctx or {}).get("reference_entities") or []),
            "db_ref_relations_count": len((db_ref_ctx or {}).get("reference_relations") or []),
            "routing_summary": plan.summary(),
            "bounded_add": {
                **badd_eval,
                "added_entities_accepted": arbiter_stats.get("arbiter_added_entities", 0),
                "added_relations_accepted": arbiter_stats.get("arbiter_added_relations", 0),
                "added_quarantined": arbiter_stats.get("arbiter_add_quarantined", 0),
            },
            "arbiter": {
                "called": arbiter_called,
                "error": arbiter_error_msg,
                "provider": arbiter_resp.get("provider"),
                "model": arbiter_resp.get("model"),
                "usage": dict(arbiter_resp.get("usage") or {}),
                **arbiter_stats,
            },
            "g5_records": g5_records,
            "verified_entities": verified_entities,
            "verified_relations": verified_relations,
            "hitl_entities": hitl_entities,
            "hitl_relations": hitl_relations,
            "rejected_items": rejected_items,
            "schema_errors": schema_errors,
            "schema_valid": len(schema_errors) == 0,
            "db_result": db_result,
            "elapsed_ms": elapsed_ms,
        }

    def ingest_document(
        self,
        text: str,
        *,
        source_title: str = "",
        citation: Mapping[str, Any] | None = None,
        a_ref: float | None = None,
        already_chunked: bool = False,
        run_arbiter: bool = True,
        persist_db: bool = False,
    ) -> dict[str, Any]:
        if already_chunked:
            chunks = [{"chunk_id": "chunk_0001", "text": text, "source_title": source_title}]
        else:
            chunks = chunk_document(text, source_title or "Untitled")

        records: list[dict[str, Any]] = []
        totals = {
            "total_chunks": len(chunks),
            "fast_path_entities": 0,
            "arbiter_entities": 0,
            "hitl_entities": 0,
            "fast_path_relations": 0,
            "arbiter_relations": 0,
            "hitl_relations": 0,
            "rejected_layer0_relations": 0,
            "verified_entities_final": 0,
            "verified_relations_final": 0,
            "hitl_entities_final": 0,
            "hitl_relations_final": 0,
            "arbiter_accepted": 0,
            "arbiter_fixed": 0,
            "arbiter_fix_quarantined": 0,
            "arbiter_rejected": 0,
            "arbiter_uncertain": 0,
            "schema_valid_chunks": 0,
        }

        for item in chunks:
            rec = self.process_chunk(
                item["text"],
                chunk_id=item["chunk_id"],
                source_title=source_title or item.get("source_title", ""),
                citation=citation,
                a_ref=a_ref,
                run_arbiter=run_arbiter,
                persist_db=persist_db,
            )
            records.append(rec)
            rs = rec["routing_summary"]
            arb = rec["arbiter"]
            totals["fast_path_entities"] += rs["fast_path_entities"]
            totals["arbiter_entities"] += rs["arbiter_entities"]
            totals["hitl_entities"] += rs["hitl_entities"]
            totals["fast_path_relations"] += rs["fast_path_relations"]
            totals["arbiter_relations"] += rs["arbiter_relations"]
            totals["hitl_relations"] += rs["hitl_relations"]
            totals["rejected_layer0_relations"] += rs["rejected_relations"]
            totals["verified_entities_final"] += len(rec["verified_entities"])
            totals["verified_relations_final"] += len(rec["verified_relations"])
            totals["hitl_entities_final"] += len(rec["hitl_entities"])
            totals["hitl_relations_final"] += len(rec["hitl_relations"])
            totals["arbiter_accepted"] += arb["arbiter_accepted"]
            totals["arbiter_fixed"] += arb["arbiter_fixed"]
            totals["arbiter_fix_quarantined"] += arb.get("arbiter_fix_quarantined", 0)
            totals["arbiter_rejected"] += arb["arbiter_rejected"]
            totals["arbiter_uncertain"] += arb["arbiter_uncertain"]
            if rec["schema_valid"]:
                totals["schema_valid_chunks"] += 1

        return {"summary": totals, "chunks": records}


    def ingest_chunks_in_batches(
        self,
        chunks: Sequence[Mapping[str, Any]],
        *,
        batch_size: int = 5,
        sync_kb_before_batch: bool = True,
        keep_static_seed: bool | None = None,
        use_db_prior: bool = False,
        use_db_verify: bool = True,
        run_arbiter: bool = True,
        persist_db: bool = True,
        verbose: bool = False,
    ) -> dict[str, Any]:
        """Xử lý danh sách chunks theo micro-batch, tự động đồng bộ KB VERIFIED từ PostgreSQL trước mỗi batch."""
        step = max(1, int(batch_size))
        num_b = (len(chunks) + step - 1) // step if chunks else 0
        records: list[dict[str, Any]] = []
        batch_sync_logs: list[dict[str, Any]] = []
        totals = {
            "total_chunks": len(chunks),
            "batch_size": step,
            "num_batches": num_b,
            "db_recovered_entities": 0,
            "g5_auto_linked_entities": 0,
            "g5_flagged_entities": 0,
            "db_ref_entities_provided": 0,
            "db_ref_relations_provided": 0,
            "fast_path_entities": 0,
            "arbiter_entities": 0,
            "hitl_entities": 0,
            "fast_path_relations": 0,
            "arbiter_relations": 0,
            "hitl_relations": 0,
            "rejected_layer0_relations": 0,
            "verified_entities_final": 0,
            "verified_relations_final": 0,
            "hitl_entities_final": 0,
            "hitl_relations_final": 0,
            "arbiter_calls": 0,
            "arbiter_skipped_chunks": 0,
            "arbiter_errors": 0,
            "arbiter_accepted": 0,
            "arbiter_fixed": 0,
            "arbiter_fix_quarantined": 0,
            "arbiter_rejected": 0,
            "arbiter_uncertain": 0,
            "schema_valid_chunks": 0,
        }

        for b_idx, start in enumerate(range(0, len(chunks), step), 1):
            t_b = time.perf_counter()
            batch = chunks[start : start + step]
            sync_info: dict[str, int] = {}
            if sync_kb_before_batch:
                sync_info = self.kb.sync_from_postgres(keep_static_seed=keep_static_seed)
                batch_sync_logs.append({"batch_index": b_idx, **sync_info})

            # Bước 1 trong micro-batch: chạy nhận diện + gọi Vertex AI Arbiter song song cho các chunk trong batch
            prepared_tasks: list[tuple[str, str, Mapping[str, Any]]] = []
            for local_i, item in enumerate(batch):
                cid = str(
                    item.get("case_id") or item.get("chunk_id") or f"chunk_{len(records)+local_i+1:04d}"
                )
                src = str(
                    item.get("source_title")
                    or (item.get("citation") or {}).get("book_title")
                    or ""
                )
                prepared_tasks.append((cid, src, item))

            def _run_recognize(task_tuple: tuple[str, str, Mapping[str, Any]]) -> dict[str, Any]:
                cid_i, src_i, item_i = task_tuple
                return self.process_chunk(
                    str(item_i["text"]),
                    chunk_id=cid_i,
                    source_title=src_i,
                    citation=item_i.get("citation") or {},
                    a_ref=item_i.get("a_ref"),
                    run_arbiter=run_arbiter,
                    persist_db=False,
                    use_db_prior=use_db_prior,
                    use_db_verify=use_db_verify,
                )

            if len(prepared_tasks) > 1 and run_arbiter:
                with concurrent.futures.ThreadPoolExecutor(max_workers=min(5, len(prepared_tasks))) as pool:
                    batch_recs = list(pool.map(_run_recognize, prepared_tasks))
            else:
                batch_recs = [_run_recognize(t) for t in prepared_tasks]

            # Bước 2 trong micro-batch: ghi tuần tự các bản ghi VERIFIED của batch vào PostgreSQL & đồng bộ Neo4j
            if persist_db:
                from schema.extract import ExtractionResult
                from services.ingest_service import flush_outbox, ingest_extraction

                ingested_in_batch = 0
                for rec in batch_recs:
                    if not rec["schema_errors"] and rec["verified_entities"]:
                        cited_payload = _build_cited_extraction_payload(
                            rec["text"],
                            rec["verified_entities"],
                            rec["verified_relations"],
                            verification_status="VERIFIED",
                        )
                        ext_model = ExtractionResult.model_validate(cited_payload)
                        ing = ingest_extraction(
                            ext_model,
                            chunk_id=rec["chunk_id"],
                            context_year=rec["context_year"],
                            context_text=rec["text"],
                            flush_neo4j=False,
                            before_commit=lambda cur, _l2id, _r=rec: _ensure_raw_document_in_tx(
                                cur,
                                chunk_id=_r["chunk_id"],
                                source_title=_r["source_title"],
                                text=_r["text"],
                            ),
                        )
                        rec["db_result"] = dict(ing)
                        ingested_in_batch += 1
                if ingested_in_batch > 0:
                    flush_outbox(limit=max(50, ingested_in_batch + 10))

            for rec in batch_recs:
                records.append(rec)
                rs = rec["routing_summary"]
                arb = rec["arbiter"]
                totals["db_recovered_entities"] += int(rec.get("db_recovered_entities", 0))
                totals["g5_auto_linked_entities"] += int(rec.get("g5_auto_linked_entities", 0))
                totals["g5_flagged_entities"] += int(rec.get("g5_flagged_entities", 0))
                totals["db_ref_entities_provided"] += int(rec.get("db_ref_entities_count", 0))
                totals["db_ref_relations_provided"] += int(rec.get("db_ref_relations_count", 0))
                totals["fast_path_entities"] += rs["fast_path_entities"]
                totals["arbiter_entities"] += rs["arbiter_entities"]
                totals["hitl_entities"] += rs["hitl_entities"]
                totals["fast_path_relations"] += rs["fast_path_relations"]
                totals["arbiter_relations"] += rs["arbiter_relations"]
                totals["hitl_relations"] += rs["hitl_relations"]
                totals["rejected_layer0_relations"] += rs["rejected_relations"]
                totals["verified_entities_final"] += len(rec["verified_entities"])
                totals["verified_relations_final"] += len(rec["verified_relations"])
                totals["hitl_entities_final"] += len(rec["hitl_entities"])
                totals["hitl_relations_final"] += len(rec["hitl_relations"])
                if arb.get("called"):
                    totals["arbiter_calls"] += 1
                else:
                    totals["arbiter_skipped_chunks"] += 1
                if arb.get("error"):
                    totals["arbiter_errors"] += 1
                totals["arbiter_accepted"] += arb["arbiter_accepted"]
                totals["arbiter_fixed"] += arb["arbiter_fixed"]
                totals["arbiter_fix_quarantined"] += arb.get("arbiter_fix_quarantined", 0)
                totals["arbiter_rejected"] += arb["arbiter_rejected"]
                totals["arbiter_uncertain"] += arb["arbiter_uncertain"]
                if rec["schema_valid"]:
                    totals["schema_valid_chunks"] += 1

            if verbose:
                kb_msg = (
                    f"KB={sync_info.get('kb_total_entities')} (DB_VERIFIED={sync_info.get('db_verified_entities')}, rel_ref={sync_info.get('db_verified_relations')})"
                    if sync_info
                    else f"KB_static={self.kb.size}"
                )
                print(
                    f"  [Batch {b_idx}/{num_b}] {len(records)}/{len(chunks)} chunks | {kb_msg} "
                    f"| FastE={totals['fast_path_entities']} | ArbE={totals['arbiter_entities']} "
                    f"| RefE/R={totals['db_ref_entities_provided']}/{totals['db_ref_relations_provided']} "
                    f"| VerE/R={totals['verified_entities_final']}/{totals['verified_relations_final']} "
                    f"| {time.perf_counter()-t_b:.1f}s",
                    flush=True,
                )

        return {
            "summary": totals,
            "batch_kb_sync_logs": batch_sync_logs,
            "chunks": records,
        }
