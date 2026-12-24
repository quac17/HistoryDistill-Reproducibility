# -*- coding: utf-8 -*-
"""Adapter tuân thủ LocalExtractor cho mô hình baseline, neural cục bộ và checkpoint PhoBERT."""
from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np

from pipeline.finetune.calibration import apply_re_rejection_threshold, softmax_logits
from pipeline.finetune.dataset_prep import (
    ATOMIC_BIO_LABELS,
    COMPOSITE_BIO_LABELS,
    DEFAULT_MAX_LOCATED_IN_CHAR_DIST,
    RE_LABELS,
    apply_gazetteer_postprocessing,
    build_extraction_payload,
    decode_dual_layer_bio,
    extract_re_pair_features,
    extract_token_features,
    is_valid_re_candidate_pair,
    merge_adjacent_bio,
    tokenize_with_offsets,
    viterbi_decode_bio,
)
from pipeline.hard_flags import collect_hard_flags
from pipeline.local_extractor import LocalExtractionCandidate
from schema.catalogs import RELATION_PAIRS

_ALLOWED_TYPE_PAIRS = {p for ps in RELATION_PAIRS.values() for p in ps}


class TrainedBaselineExtractor:
    """Nạp gói artifact từ --mode local-baseline (Linear Dual-Layer NER + Pair-Context RE)."""

    def __init__(self, artifact_dir: Path, *, use_gazetteer: bool = False) -> None:
        self.artifact_dir = Path(artifact_dir)
        self.use_gazetteer = use_gazetteer
        meta = json.loads((self.artifact_dir / "metadata.json").read_text(encoding="utf-8"))
        self.t_ner_atomic = float(meta.get("temperature_ner_atomic", 1.0))
        self.t_ner_composite = float(meta.get("temperature_ner_composite", 1.0))
        self.t_re = float(meta.get("temperature_re", 1.0))
        self.min_rel_prob = float(meta.get("min_rel_prob", 0.35))
        self.min_tail_rel_prob = meta.get("min_tail_rel_prob")
        self.tail_class_ids = set(meta.get("tail_class_ids") or []) or None
        self.max_located_in_char_dist = int(meta.get("max_located_in_char_dist", DEFAULT_MAX_LOCATED_IN_CHAR_DIST))
        with (self.artifact_dir / "models.pkl").open("rb") as fh:
            bundle = pickle.load(fh)
        self.lexicon = bundle.get("lexicon")
        self.ner_vec = bundle["ner_vec"]
        self.clf_atomic = bundle["clf_atomic"]
        self.clf_composite = bundle["clf_composite"]
        self.re_vec = bundle["re_vec"]
        self.clf_re = bundle["clf_re"]

    def predict_relations_for_entities(
        self,
        text: str,
        entities: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[float]]:
        rel_preds: list[dict[str, Any]] = []
        rel_confs: list[float] = []
        if len(entities) < 2:
            return rel_preds, rel_confs

        pair_feats: list[dict[str, Any]] = []
        pair_meta: list[tuple[str, str]] = []
        for h in entities:
            for t in entities:
                if not is_valid_re_candidate_pair(
                    text, h, t, max_located_in_char_dist=self.max_located_in_char_dist
                ):
                    continue
                pair_feats.append(extract_re_pair_features(text, h, t))
                pair_meta.append((h["local_id"], t["local_id"]))

        if pair_feats:
            x_re = self.re_vec.transform(pair_feats)
            logits_re = self.clf_re.decision_function(x_re)
            if logits_re.ndim == 1:
                logits_re = np.stack([-logits_re, logits_re], axis=-1)
            probs_re = softmax_logits(logits_re, temperature=self.t_re)
            classes = list(self.clf_re.classes_)
            full_probs = np.zeros((len(pair_meta), len(RE_LABELS)), dtype=np.float64)
            for col, cid in enumerate(classes):
                full_probs[:, int(cid)] = probs_re[:, col]
            for row_idx, (h_id, t_id) in enumerate(pair_meta):
                label_id, conf = apply_re_rejection_threshold(
                    full_probs[row_idx],
                    min_rel_prob=self.min_rel_prob,
                    tail_class_ids=self.tail_class_ids,
                    min_tail_rel_prob=self.min_tail_rel_prob,
                )
                rel_confs.append(conf)
                rel_preds.append({
                    "head_local_id": h_id,
                    "tail_local_id": t_id,
                    "label": RE_LABELS[label_id],
                    "confidence": conf,
                })
        return rel_preds, rel_confs

    def extract(self, text: str) -> LocalExtractionCandidate:
        tokens = tokenize_with_offsets(text)
        if not tokens:
            return LocalExtractionCandidate(
                confidence=0.0,
                proposed_relation_types=[],
                hard_flags=collect_hard_flags(text, []),
                raw_payload={"entities": [], "relations": []},
            )

        feats = [extract_token_features(tokens, i, self.lexicon) for i in range(len(tokens))]
        x_ner = self.ner_vec.transform(feats)

        logits_a = self.clf_atomic.decision_function(x_ner)
        if logits_a.ndim == 1:
            logits_a = np.stack([-logits_a, logits_a], axis=-1)
        probs_a = softmax_logits(logits_a, temperature=self.t_ner_atomic)
        classes_a = list(self.clf_atomic.classes_)
        idx_a = np.argmax(probs_a, axis=-1)
        a_full = np.full((len(tokens), len(ATOMIC_BIO_LABELS)), 1e-6, dtype=np.float64)
        for col, lbl_id in enumerate(classes_a):
            a_full[:, int(lbl_id)] = probs_a[:, col]
        tags_a = viterbi_decode_bio(tokens, a_full, ATOMIC_BIO_LABELS)
        confs_a = [float(probs_a[row, int(col)]) for row, col in enumerate(idx_a)]

        logits_c = self.clf_composite.decision_function(x_ner)
        if logits_c.ndim == 1:
            logits_c = np.stack([-logits_c, logits_c], axis=-1)
        probs_c = softmax_logits(logits_c, temperature=self.t_ner_composite)
        classes_c = list(self.clf_composite.classes_)
        idx_c = np.argmax(probs_c, axis=-1)
        c_full = np.full((len(tokens), len(COMPOSITE_BIO_LABELS)), 1e-6, dtype=np.float64)
        for col, lbl_id in enumerate(classes_c):
            c_full[:, int(lbl_id)] = probs_c[:, col]
        tags_c = viterbi_decode_bio(tokens, c_full, COMPOSITE_BIO_LABELS)
        confs_c = [float(probs_c[row, int(col)]) for row, col in enumerate(idx_c)]

        entities = decode_dual_layer_bio(text, tokens, tags_a, tags_c, confs_a, confs_c)
        if self.use_gazetteer:
            entities = apply_gazetteer_postprocessing(text, entities)
        rel_preds, rel_confs = self.predict_relations_for_entities(text, entities)

        payload = build_extraction_payload(text, entities, rel_preds)
        proposed_rtypes = [r["relation_type"] for r in payload["relations"]]
        all_confs = [float(e["confidence"]) for e in entities] + rel_confs
        chunk_conf = min(all_confs) if all_confs else 0.0
        flags = collect_hard_flags(text, proposed_rtypes)
        return LocalExtractionCandidate(
            confidence=round(chunk_conf, 4),
            proposed_relation_types=proposed_rtypes,
            hard_flags=flags,
            raw_payload=payload,
        )


class PhoBertLocalExtractor:
    """Nạp checkpoint PyTorch Dual-Layer NER + Typed-Marker RE đã train trên Colab."""

    def __init__(
        self,
        checkpoint_dir: Path,
        *,
        device: str = "cpu",
        use_gazetteer: bool = False,
    ) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.device = device
        self.use_gazetteer = use_gazetteer
        self.meta = json.loads((self.checkpoint_dir / "metadata.json").read_text(encoding="utf-8"))

    def extract(self, text: str) -> LocalExtractionCandidate:
        from pipeline.finetune.train_phobert import infer_phobert_checkpoint

        return infer_phobert_checkpoint(
            self.checkpoint_dir,
            text,
            device=self.device,
            use_gazetteer=self.use_gazetteer,
        )
