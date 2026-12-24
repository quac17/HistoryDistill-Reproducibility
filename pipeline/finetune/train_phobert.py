# -*- coding: utf-8 -*-
"""Huấn luyện và đánh giá luồng Dual-Layer BIO NER + Pair-Context/Typed-Marker RE.

Hỗ trợ 3 chế độ:
1. `--mode local-baseline`: Huấn luyện cả **Local Linear (Logistic)** lẫn **Local Neural (PyTorch BiGRU + Focal Loss)**
   trên train (90 ca), hiệu chuẩn nhiệt độ trên eval (19 ca), chấm cả End-to-End và Oracle-Entity RE bằng `score_q1`.
2. `--mode smoke-torch`: Kiểm chứng toàn bộ vòng lặp PyTorch Dual-Layer Transformer NER + Focal-Loss RE
   với cấu hình RoBERTa thu gọn (không cần tải mạng).
3. `--mode phobert`: Chạy fine-tune đầy đủ `vinai/phobert-base-v2` trên Google Colab GPU T4.
"""
from __future__ import annotations

import os

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


def _ensure_torch_compat() -> None:
    """Tránh lỗi access violation của C-extension optree khi chạy PyTorch CPU trên Windows."""
    if os.name == "nt" and "optree" not in sys.modules:
        sys.modules["optree"] = None
    import torch
    import torch.utils._pytree as _pytree

    if os.name == "nt":
        _pytree._cxx_pytree_dynamo_traceable = False
        if not torch.cuda.is_available():
            torch.set_num_threads(1)

import argparse
import json
import pickle
import random
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.gold_models import ExtractGoldCase  # noqa: E402
from eval.score_q1 import aggregate_q1, score_extract_case  # noqa: E402
from pipeline.finetune.calibration import (  # noqa: E402
    apply_re_rejection_threshold,
    expected_calibration_error,
    fit_re_rejection_threshold,
    fit_re_tiered_thresholds,
    fit_temperature,
    select_fast_path_threshold,
    softmax_logits,
)
from pipeline.finetune.dataset_prep import (  # noqa: E402
    ATOMIC_BIO_LABELS,
    COMPOSITE_BIO_LABELS,
    DEFAULT_MAX_LOCATED_IN_CHAR_DIST,
    RE_LABELS,
    apply_gazetteer_postprocessing,
    build_extraction_payload,
    build_postgresql_gazetteer,
    build_re_examples,
    build_train_lexicon,
    decode_dual_layer_bio,
    encode_dual_layer_bio,
    evaluate_span_recovery,
    extract_re_pair_features,
    extract_token_features,
    is_valid_re_candidate_pair,
    load_jsonl,
    merge_adjacent_bio,
    tokenize_with_offsets,
    viterbi_decode_bio,
)
from pipeline.hard_flags import collect_hard_flags  # noqa: E402
from pipeline.local_extractor import LocalExtractionCandidate  # noqa: E402
from pipeline.routing import decide_route  # noqa: E402
from schema.catalogs import RELATION_PAIRS  # noqa: E402

DEFAULT_SPLITS_DIR = ROOT / "data" / "gold" / "splits" / "extract"
DEFAULT_OUT_DIR = ROOT / "data" / "eval" / "finetune_runs"
_ALLOWED_TYPE_PAIRS = {p for ps in RELATION_PAIRS.values() for p in ps}


def _aggregate_per_class(case_reports: list[dict[str, Any]]) -> dict[str, Any]:
    ent_counts: dict[str, dict[str, int]] = {}
    rel_counts: dict[str, dict[str, int]] = {}
    for rep in case_reports:
        for etype, stats in rep.get("ner_strict", {}).get("per_type", {}).items():
            bucket = ent_counts.setdefault(etype, {"tp": 0, "fp": 0, "fn": 0})
            bucket["tp"] += int(stats["tp"])
            bucket["fp"] += int(stats["fp"])
            bucket["fn"] += int(stats["fn"])
        for rtype, stats in rep.get("relation", {}).get("per_relation", {}).items():
            bucket = rel_counts.setdefault(rtype, {"tp": 0, "fp": 0, "fn": 0})
            bucket["tp"] += int(stats["tp"])
            bucket["fp"] += int(stats["fp"])
            bucket["fn"] += int(stats["fn"])

    def _finish(counts: dict[str, dict[str, int]]) -> dict[str, dict[str, float | int]]:
        out: dict[str, dict[str, float | int]] = {}
        for k in sorted(counts):
            c = counts[k]
            tp, fp, fn = c["tp"], c["fp"], c["fn"]
            p = tp / (tp + fp) if tp + fp else 0.0
            r = tp / (tp + fn) if tp + fn else 0.0
            f1 = (2 * p * r / (p + r)) if (p + r) else 0.0
            out[k] = {
                "precision": round(p, 4),
                "recall": round(r, 4),
                "f1": round(f1, 4),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "support": tp + fn,
            }
        return out

    return {"per_entity_type": _finish(ent_counts), "per_relation_type": _finish(rel_counts)}


def _evaluate_cases_with_extractor(
    cases: list[dict[str, Any]],
    extractor: Any,
) -> tuple[dict[str, Any], list[float], list[bool]]:
    reports: list[dict[str, Any]] = []
    branch_counts: Counter[str] = Counter()
    chunk_confs: list[float] = []
    chunk_perfect: list[bool] = []

    for case in cases:
        t0 = time.perf_counter()
        cand: LocalExtractionCandidate = extractor.extract(case["text"])
        latency_ms = (time.perf_counter() - t0) * 1000.0
        decision = decide_route(cand.confidence, cand.hard_flags)
        branch_counts[decision.branch] += 1

        gold_payload = {
            k: v
            for k, v in case.items()
            if k in ("case_id", "text", "entities", "relations")
        }
        gold = ExtractGoldCase.model_validate(gold_payload)
        rep = score_extract_case(gold, prediction_raw=cand.raw_payload, latency_ms=round(latency_ms, 2))
        rep["routing_branch"] = decision.branch
        rep["routing_confidence"] = cand.confidence
        rep["hard_flags"] = cand.hard_flags
        reports.append(rep)

        chunk_confs.append(cand.confidence)
        chunk_perfect.append(rep["schema_ok"] and rep["ner_strict"]["f1"] >= 0.85 and rep["relation"]["micro"]["f1"] >= 0.85)

    summary = aggregate_q1(reports)
    summary["routing_distribution"] = dict(branch_counts)
    summary["breakdown"] = _aggregate_per_class(reports)
    return summary, chunk_confs, chunk_perfect


def _evaluate_oracle_entity_re(
    cases: list[dict[str, Any]],
    predict_fn: Any,
) -> dict[str, Any]:
    """Đánh giá riêng mô hình phân loại quan hệ khi cho sẵn thực thể chuẩn (Oracle Entities)."""
    reports: list[dict[str, Any]] = []
    for case in cases:
        text = case["text"]
        gold_entities = [
            {
                "local_id": e.get("local_id") or f"e{idx}",
                "entity_type": e["entity_type"],
                "canonical_name": e["canonical_name"],
                "start": e["start"],
                "end": e["end"],
            }
            for idx, e in enumerate(case.get("entities", []), 1)
        ]
        t0 = time.perf_counter()
        rel_preds, _ = predict_fn(text, gold_entities)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        payload = build_extraction_payload(text, gold_entities, rel_preds)

        gold_payload = {
            k: v
            for k, v in case.items()
            if k in ("case_id", "text", "entities", "relations")
        }
        gold = ExtractGoldCase.model_validate(gold_payload)
        reports.append(score_extract_case(gold, prediction_raw=payload, latency_ms=round(latency_ms, 2)))

    summary = aggregate_q1(reports)
    summary["breakdown"] = _aggregate_per_class(reports)
    return {k: v for k, v in summary.items() if k != "case_reports"}


def _build_local_neural_components():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.set_num_threads(1)

    class PureAdamW:
        """AdamW thuần tensor PyTorch, tránh gọi torch._dynamo/optree bị lỗi DLL trên Windows."""

        def __init__(self, params, lr: float = 3e-3, weight_decay: float = 0.01) -> None:
            self.params = [p for p in params if p.requires_grad]
            self.lr = lr
            self.weight_decay = weight_decay
            self.t = 0
            self.m = [torch.zeros_like(p) for p in self.params]
            self.v = [torch.zeros_like(p) for p in self.params]

        def zero_grad(self) -> None:
            for p in self.params:
                if p.grad is not None:
                    p.grad.zero_()

        def step(self) -> None:
            self.t += 1
            b1, b2, eps = 0.9, 0.999, 1e-8
            with torch.no_grad():
                for idx, p in enumerate(self.params):
                    if p.grad is None:
                        continue
                    g = p.grad
                    if self.weight_decay:
                        p.mul_(1.0 - self.lr * self.weight_decay)
                    self.m[idx].mul_(b1).add_(g, alpha=1.0 - b1)
                    self.v[idx].mul_(b2).addcmul_(g, g, value=1.0 - b2)
                    m_hat = self.m[idx] / (1.0 - b1 ** self.t)
                    v_hat = self.v[idx] / (1.0 - b2 ** self.t)
                    p.addcdiv_(m_hat, v_hat.sqrt().add_(eps), value=-self.lr)

    class FocalLoss(nn.Module):
        def __init__(self, gamma: float = 2.0) -> None:
            super().__init__()
            self.gamma = gamma

        def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
            ce = F.cross_entropy(logits, targets, reduction="none")
            pt = torch.exp(-ce)
            return (((1.0 - pt) ** self.gamma) * ce).mean()

    class LinearChainCRF(nn.Module):
        """Tầng CRF tuyến tính thuần PyTorch (Forward NLL + Viterbi decode), không phụ thuộc gói ngoài."""

        def __init__(self, num_tags: int) -> None:
            super().__init__()
            self.num_tags = num_tags
            self.start_trans = nn.Parameter(torch.zeros(num_tags))
            self.end_trans = nn.Parameter(torch.zeros(num_tags))
            self.trans = nn.Parameter(torch.zeros(num_tags, num_tags))

        def neg_log_likelihood(self, emissions: torch.Tensor, tags: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
            # emissions: [B, T, C], tags: [B, T], mask: [B, T] (bool/0-1)
            bsz, seq_len, _ = emissions.shape
            if mask is None:
                mask = torch.ones((bsz, seq_len), dtype=torch.bool, device=emissions.device)
            else:
                mask = mask.bool()

            # Gold path score
            first_tags = tags[:, 0]
            gold = self.start_trans[first_tags] + emissions[torch.arange(bsz, device=emissions.device), 0, first_tags]
            for t in range(1, seq_len):
                m_t = mask[:, t].float()
                emit_t = emissions[torch.arange(bsz, device=emissions.device), t, tags[:, t]]
                trans_t = self.trans[tags[:, t - 1], tags[:, t]]
                gold = gold + (emit_t + trans_t) * m_t
            last_idx = mask.long().sum(dim=1) - 1
            last_tags = tags[torch.arange(bsz, device=emissions.device), last_idx]
            gold = gold + self.end_trans[last_tags]

            # Partition function (Forward algorithm)
            alpha = self.start_trans.unsqueeze(0) + emissions[:, 0, :]  # [B, C]
            for t in range(1, seq_len):
                m_t = mask[:, t].unsqueeze(1)
                emit_t = emissions[:, t, :].unsqueeze(1)  # [B, 1, C]
                next_score = alpha.unsqueeze(2) + self.trans.unsqueeze(0) + emit_t  # [B, C, C]
                next_alpha = torch.logsumexp(next_score, dim=1)  # [B, C]
                alpha = torch.where(m_t, next_alpha, alpha)
            partition = torch.logsumexp(alpha + self.end_trans.unsqueeze(0), dim=1)
            return (partition - gold).mean()

        def viterbi_decode(self, emissions: torch.Tensor, mask: torch.Tensor | None = None) -> list[list[int]]:
            bsz, seq_len, num_tags = emissions.shape
            if mask is None:
                mask = torch.ones((bsz, seq_len), dtype=torch.bool, device=emissions.device)
            else:
                mask = mask.bool()
            results: list[list[int]] = []
            for b in range(bsz):
                valid_len = int(mask[b].long().sum().item())
                if valid_len <= 0:
                    results.append([])
                    continue
                score = self.start_trans + emissions[b, 0]
                history: list[torch.Tensor] = []
                for t in range(1, valid_len):
                    next_s = score.unsqueeze(1) + self.trans
                    best_s, best_idx = next_s.max(dim=0)
                    score = best_s + emissions[b, t]
                    history.append(best_idx)
                score = score + self.end_trans
                best_last = int(score.argmax(dim=0).item())
                path = [best_last]
                for back in reversed(history):
                    best_last = int(back[best_last].item())
                    path.append(best_last)
                path.reverse()
                results.append(path)
            return results

    class LocalBiGRUNER(nn.Module):
        def __init__(self, vocab_size: int, emb_dim: int, hidden: int, n_atom: int, n_comp: int) -> None:
            super().__init__()
            self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
            self.feat_proj = nn.Linear(10, 24)
            self.gru = nn.GRU(emb_dim + 24, hidden, num_layers=1, batch_first=True, bidirectional=True)
            self.drop = nn.Dropout(0.2)
            self.head_atom = nn.Linear(hidden * 2, n_atom)
            self.head_comp = nn.Linear(hidden * 2, n_comp)
            self.crf_atom = LinearChainCRF(n_atom)
            self.crf_comp = LinearChainCRF(n_comp)

        def forward(self, word_ids: torch.Tensor, num_feats: torch.Tensor):
            x = torch.cat([self.emb(word_ids), torch.relu(self.feat_proj(num_feats))], dim=-1)
            seq, _ = self.gru(self.drop(x))
            seq = self.drop(seq)
            return self.head_atom(seq), self.head_comp(seq)

    class LocalNeuralPairRE(nn.Module):
        def __init__(self, in_dim: int, hidden: int, n_classes: int) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(in_dim, hidden),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(hidden, n_classes),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x)

    return torch, nn, PureAdamW, FocalLoss, LocalBiGRUNER, LocalNeuralPairRE


def _train_and_eval_local_neural(
    train_cases: list[dict[str, Any]],
    eval_cases: list[dict[str, Any]],
    test_cases: list[dict[str, Any]],
    *,
    re_vec: Any,
    lexicon: dict[str, set[str]],
    neg_ratio: float = 2.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Huấn luyện mô hình mạng nơ-ron PyTorch cục bộ (BiGRU Dual-Layer NER + Focal-Loss Pair RE) trên CPU."""
    torch, nn, PureAdamW, FocalLoss, LocalBiGRUNER, LocalNeuralPairRE = _build_local_neural_components()
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    t_start = time.perf_counter()
    atom_id = {l: i for i, l in enumerate(ATOMIC_BIO_LABELS)}
    comp_id = {l: i for i, l in enumerate(COMPOSITE_BIO_LABELS)}

    # Từ điển từ chỉ lấy từ train
    word_counts: Counter[str] = Counter()
    train_encs = [encode_dual_layer_bio(c) for c in train_cases]
    for enc in train_encs:
        for tok in enc["tokens"]:
            word_counts[tok.surface.lower()] += 1
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for w, cnt in word_counts.items():
        if cnt >= 1:
            vocab[w] = len(vocab)

    gazetteer = build_postgresql_gazetteer()

    def _encode_seq(tokens: list[Any]):
        w_ids = [vocab.get(tok.surface.lower(), 1) for tok in tokens]
        num = []
        for idx, tok in enumerate(tokens):
            s = tok.surface
            f = extract_token_features(tokens, idx, lexicon, gazetteer=gazetteer)
            has_lex = any(k.startswith("lex_") for k in f)
            num.append([
                1.0 if s[:1].isupper() else 0.0,
                1.0 if s.isupper() else 0.0,
                1.0 if any(ch.isdigit() for ch in s) else 0.0,
                1.0 if f["is_hist_cue"] else 0.0,
                1.0 if has_lex else 0.0,
                1.0 if f["prev_title"] else 0.0,
                1.0 if f.get("gz_Person") else 0.0,
                1.0 if f.get("gz_Place") else 0.0,
                1.0 if f.get("gz_Group") else 0.0,
                1.0 if (f.get("gz_TimeSpan") or f.get("gz_era") or f.get("gz_ganzhi")) else 0.0,
            ])
        return torch.tensor([w_ids], dtype=torch.long), torch.tensor([num], dtype=torch.float32)

    ner_net = LocalBiGRUNER(len(vocab), emb_dim=64, hidden=64, n_atom=len(ATOMIC_BIO_LABELS), n_comp=len(COMPOSITE_BIO_LABELS))
    opt_ner = PureAdamW(ner_net.parameters(), lr=4e-3, weight_decay=0.01)

    for _epoch in range(10):
        ner_net.train()
        order = list(range(len(train_encs)))
        random.shuffle(order)
        for i in order:
            enc = train_encs[i]
            w_t, n_t = _encode_seq(enc["tokens"])
            ya = torch.tensor([[atom_id[t] for t in enc["atomic_tags"]]], dtype=torch.long)
            yc = torch.tensor([[comp_id[t] for t in enc["composite_tags"]]], dtype=torch.long)
            opt_ner.zero_grad()
            la, lc = ner_net(w_t, n_t)
            loss = ner_net.crf_atom.neg_log_likelihood(la, ya) + ner_net.crf_comp.neg_log_likelihood(lc, yc)
            loss.backward()
            opt_ner.step()

    # Huấn luyện Pair-Context Neural RE với Focal Loss (gamma = 2.0)
    re_train_rows = []
    for c in train_cases:
        for ex in build_re_examples(c, is_train=True, neg_ratio=neg_ratio, seed=seed):
            re_train_rows.append((extract_re_pair_features(c["text"], ex["head"], ex["tail"]), ex["label_id"]))

    x_re_tr = torch.tensor(re_vec.transform([r[0] for r in re_train_rows]).toarray(), dtype=torch.float32)
    y_re_tr = torch.tensor([r[1] for r in re_train_rows], dtype=torch.long)

    re_net = LocalNeuralPairRE(x_re_tr.shape[1], hidden=128, n_classes=len(RE_LABELS))
    opt_re = PureAdamW(re_net.parameters(), lr=3e-3, weight_decay=0.01)
    focal = FocalLoss(gamma=2.0)

    for _epoch in range(22):
        re_net.train()
        perm = torch.randperm(x_re_tr.size(0))
        for start in range(0, x_re_tr.size(0), 32):
            idx_b = perm[start : start + 32]
            opt_re.zero_grad()
            logits = re_net(x_re_tr[idx_b])
            loss = focal(logits, y_re_tr[idx_b])
            loss.backward()
            opt_re.step()

    train_seconds = time.perf_counter() - t_start

    # Hiệu chuẩn nhiệt độ trên eval
    ner_net.eval()
    re_net.eval()
    eval_la, eval_ya, eval_lc, eval_yc = [], [], [], []
    with torch.no_grad():
        for c in eval_cases:
            enc = encode_dual_layer_bio(c)
            w_t, n_t = _encode_seq(enc["tokens"])
            la, lc = ner_net(w_t, n_t)
            eval_la.extend(la[0].numpy().tolist())
            eval_lc.extend(lc[0].numpy().tolist())
            eval_ya.extend([atom_id[t] for t in enc["atomic_tags"]])
            eval_yc.extend([comp_id[t] for t in enc["composite_tags"]])

    t_atom = fit_temperature(eval_la, eval_ya)
    t_comp = fit_temperature(eval_lc, eval_yc)
    ece_atom_before = expected_calibration_error(softmax_logits(eval_la, 1.0), eval_ya)
    ece_atom_after = expected_calibration_error(softmax_logits(eval_la, t_atom), eval_ya)

    re_eval_rows = []
    for c in eval_cases:
        for ex in build_re_examples(c, is_train=False):
            re_eval_rows.append((extract_re_pair_features(c["text"], ex["head"], ex["tail"]), ex["label_id"]))
    x_re_ev = torch.tensor(re_vec.transform([r[0] for r in re_eval_rows]).toarray(), dtype=torch.float32)
    y_re_ev = np.array([r[1] for r in re_eval_rows], dtype=np.int64)
    with torch.no_grad():
        logits_re_ev = re_net(x_re_ev).numpy()
    t_re = fit_temperature(logits_re_ev, y_re_ev)
    probs_re_ev = softmax_logits(logits_re_ev, t_re)
    ece_re_before = expected_calibration_error(softmax_logits(logits_re_ev, 1.0), y_re_ev)
    ece_re_after = expected_calibration_error(probs_re_ev, y_re_ev)
    re_thr_info = fit_re_rejection_threshold(probs_re_ev, y_re_ev, no_rel_index=0)
    min_rel_prob = float(re_thr_info["min_rel_prob"])

    def _predict_re_pairs(text: str, entities: list[dict[str, Any]]):
        preds, confs = [], []
        if len(entities) < 2:
            return preds, confs
        feats_list, meta_list = [], []
        for h in entities:
            for t in entities:
                if h["local_id"] != t["local_id"] and (h["entity_type"], t["entity_type"]) in _ALLOWED_TYPE_PAIRS:
                    feats_list.append(extract_re_pair_features(text, h, t))
                    meta_list.append((h["local_id"], t["local_id"]))
        if not feats_list:
            return preds, confs
        xb = torch.tensor(re_vec.transform(feats_list).toarray(), dtype=torch.float32)
        with torch.no_grad():
            probs = softmax_logits(re_net(xb).numpy(), temperature=t_re)
        for idx_r, (h_id, t_id) in enumerate(meta_list):
            cls_id, conf = apply_re_rejection_threshold(probs[idx_r], min_rel_prob=min_rel_prob)
            confs.append(conf)
            preds.append({"head_local_id": h_id, "tail_local_id": t_id, "label": RE_LABELS[cls_id], "confidence": conf})
        return preds, confs

    class _NeuralExtractor:
        def extract(self, text: str) -> LocalExtractionCandidate:
            toks = tokenize_with_offsets(text)
            if not toks:
                return LocalExtractionCandidate(0.0, [], collect_hard_flags(text, []), {"entities": [], "relations": []})
            w_t, n_t = _encode_seq(toks)
            with torch.no_grad():
                la, lc = ner_net(w_t, n_t)
                ia = ner_net.crf_atom.viterbi_decode(la)[0]
                ic = ner_net.crf_comp.viterbi_decode(lc)[0]
            pa = softmax_logits(la[0].numpy(), temperature=t_atom)
            pc = softmax_logits(lc[0].numpy(), temperature=t_comp)
            tags_a = merge_adjacent_bio(toks, [ATOMIC_BIO_LABELS[int(x)] for x in ia])
            tags_c = merge_adjacent_bio(toks, [COMPOSITE_BIO_LABELS[int(x)] for x in ic])
            confs_a = [float(pa[r, int(c)]) for r, c in enumerate(ia)]
            confs_c = [float(pc[r, int(c)]) for r, c in enumerate(ic)]
            ents = decode_dual_layer_bio(text, toks, tags_a, tags_c, confs_a, confs_c)
            ents = apply_gazetteer_postprocessing(text, ents, gazetteer=gazetteer)
            rel_preds, rel_confs = _predict_re_pairs(text, ents)
            payload = build_extraction_payload(text, ents, rel_preds)
            proposed = [r["relation_type"] for r in payload["relations"]]
            all_c = [float(e["confidence"]) for e in ents] + rel_confs
            chunk_c = min(all_c) if all_c else 0.0
            return LocalExtractionCandidate(round(chunk_c, 4), proposed, collect_hard_flags(text, proposed), payload)

    ext = _NeuralExtractor()
    eval_e2e, _, _ = _evaluate_cases_with_extractor(eval_cases, ext)
    test_e2e, _, _ = _evaluate_cases_with_extractor(test_cases, ext)
    eval_oracle_re = _evaluate_oracle_entity_re(eval_cases, _predict_re_pairs)
    test_oracle_re = _evaluate_oracle_entity_re(test_cases, _predict_re_pairs)

    return {
        "train_time_seconds": round(train_seconds, 2),
        "vocab_size": len(vocab),
        "calibration": {
            "ner_atomic": {"temperature": t_atom, "ece_before": round(ece_atom_before, 4), "ece_after": round(ece_atom_after, 4)},
            "ner_composite": {"temperature": t_comp},
            "re": {"temperature": t_re, "ece_before": round(ece_re_before, 4), "ece_after": round(ece_re_after, 4)},
        },
        "eval_end_to_end": {k: v for k, v in eval_e2e.items() if k != "case_reports"},
        "test_end_to_end": {k: v for k, v in test_e2e.items() if k != "case_reports"},
        "eval_oracle_entity_re": eval_oracle_re,
        "test_oracle_entity_re": test_oracle_re,
    }


def run_local_baseline(
    splits_dir: Path,
    out_dir: Path,
    *,
    neg_ratio: float = 2.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Huấn luyện baseline cục bộ (Linear + PyTorch Neural + Temperature Scaling) và chấm eval/test."""
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import LogisticRegression

    train_cases = load_jsonl(splits_dir / "train.jsonl")
    eval_cases = load_jsonl(splits_dir / "eval.jsonl")
    test_cases = load_jsonl(splits_dir / "test.jsonl")

    t_lin_start = time.perf_counter()
    lexicon = build_train_lexicon(train_cases)

    # 1. Dual-Layer BIO NER
    x_ner_train, y_atom_train, y_comp_train = [], [], []
    atom_id = {l: i for i, l in enumerate(ATOMIC_BIO_LABELS)}
    comp_id = {l: i for i, l in enumerate(COMPOSITE_BIO_LABELS)}

    for case in train_cases:
        enc = encode_dual_layer_bio(case)
        toks = enc["tokens"]
        for idx in range(len(toks)):
            x_ner_train.append(extract_token_features(toks, idx, lexicon))
            y_atom_train.append(atom_id[enc["atomic_tags"][idx]])
            y_comp_train.append(comp_id[enc["composite_tags"][idx]])

    ner_vec = DictVectorizer(sparse=True)
    x_ner_mat = ner_vec.fit_transform(x_ner_train)

    clf_atomic = LogisticRegression(max_iter=350, C=1.5, random_state=seed)
    clf_atomic.fit(x_ner_mat, y_atom_train)

    clf_composite = LogisticRegression(max_iter=350, C=1.5, random_state=seed)
    clf_composite.fit(x_ner_mat, y_comp_train)

    # 2. Pair-Context RE (sửa lỗi TfidfVectorizer làm mất marker)
    re_train_examples: list[dict[str, Any]] = []
    re_train_feats: list[dict[str, Any]] = []
    for case in train_cases:
        exs = build_re_examples(case, is_train=True, neg_ratio=neg_ratio, seed=seed)
        re_train_examples.extend(exs)
        for ex in exs:
            re_train_feats.append(extract_re_pair_features(case["text"], ex["head"], ex["tail"]))

    re_vec = DictVectorizer(sparse=True)
    x_re_mat = re_vec.fit_transform(re_train_feats)
    y_re_train = [ex["label_id"] for ex in re_train_examples]

    clf_re = LogisticRegression(max_iter=350, C=1.5, class_weight="balanced", random_state=seed)
    clf_re.fit(x_re_mat, y_re_train)
    lin_train_seconds = time.perf_counter() - t_lin_start

    # 3. Hiệu chuẩn Temperature Scaling trên eval.jsonl
    x_ner_eval, y_atom_eval, y_comp_eval = [], [], []
    for case in eval_cases:
        enc = encode_dual_layer_bio(case)
        toks = enc["tokens"]
        for idx in range(len(toks)):
            x_ner_eval.append(extract_token_features(toks, idx, lexicon))
            y_atom_eval.append(atom_id[enc["atomic_tags"][idx]])
            y_comp_eval.append(comp_id[enc["composite_tags"][idx]])

    x_ner_eval_mat = ner_vec.transform(x_ner_eval)
    logits_atom_eval = clf_atomic.decision_function(x_ner_eval_mat)
    atom_cls_map = {int(c): i for i, c in enumerate(clf_atomic.classes_)}
    y_atom_eval_mapped = np.array([atom_cls_map.get(y, 0) for y in y_atom_eval], dtype=np.int64)
    ece_atom_before = expected_calibration_error(softmax_logits(logits_atom_eval, 1.0), y_atom_eval_mapped)
    t_atom = fit_temperature(logits_atom_eval, y_atom_eval_mapped)
    ece_atom_after = expected_calibration_error(softmax_logits(logits_atom_eval, t_atom), y_atom_eval_mapped)

    logits_comp_eval = clf_composite.decision_function(x_ner_eval_mat)
    comp_cls_map = {int(c): i for i, c in enumerate(clf_composite.classes_)}
    y_comp_eval_mapped = np.array([comp_cls_map.get(y, 0) for y in y_comp_eval], dtype=np.int64)
    ece_comp_before = expected_calibration_error(softmax_logits(logits_comp_eval, 1.0), y_comp_eval_mapped)
    t_comp = fit_temperature(logits_comp_eval, y_comp_eval_mapped)
    ece_comp_after = expected_calibration_error(softmax_logits(logits_comp_eval, t_comp), y_comp_eval_mapped)

    re_eval_examples: list[dict[str, Any]] = []
    re_eval_feats: list[dict[str, Any]] = []
    for case in eval_cases:
        exs = build_re_examples(case, is_train=False)
        re_eval_examples.extend(exs)
        for ex in exs:
            re_eval_feats.append(extract_re_pair_features(case["text"], ex["head"], ex["tail"]))

    x_re_eval_mat = re_vec.transform(re_eval_feats)
    logits_re_eval = clf_re.decision_function(x_re_eval_mat)
    re_cls_map = {int(c): i for i, c in enumerate(clf_re.classes_)}
    y_re_eval_mapped = np.array([re_cls_map.get(ex["label_id"], 0) for ex in re_eval_examples], dtype=np.int64)
    ece_re_before = expected_calibration_error(softmax_logits(logits_re_eval, 1.0), y_re_eval_mapped)
    t_re = fit_temperature(logits_re_eval, y_re_eval_mapped)
    probs_re_eval = softmax_logits(logits_re_eval, t_re)
    ece_re_after = expected_calibration_error(probs_re_eval, y_re_eval_mapped)
    full_probs_re_eval = np.zeros((len(re_eval_examples), len(RE_LABELS)), dtype=np.float64)
    for col_i, cls_val in enumerate(clf_re.classes_):
        full_probs_re_eval[:, int(cls_val)] = probs_re_eval[:, col_i]
    re_thr_info = fit_re_rejection_threshold(
        full_probs_re_eval,
        np.array([ex["label_id"] for ex in re_eval_examples], dtype=np.int64),
        no_rel_index=0,
    )
    min_rel_prob = float(re_thr_info["min_rel_prob"])

    # 4. Lưu artifact & chấm điểm End-to-End + Oracle-Entity RE
    run_dir = out_dir / "local_baseline"
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "models.pkl").open("wb") as fh:
        pickle.dump({
            "lexicon": lexicon,
            "ner_vec": ner_vec,
            "clf_atomic": clf_atomic,
            "clf_composite": clf_composite,
            "re_vec": re_vec,
            "clf_re": clf_re,
        }, fh)
    metadata = {
        "mode": "local-baseline",
        "seed": seed,
        "neg_ratio": neg_ratio,
        "train_time_seconds": round(lin_train_seconds, 2),
        "model_size_kb": round((run_dir / "models.pkl").stat().st_size / 1024.0, 1),
        "temperature_ner_atomic": t_atom,
        "temperature_ner_composite": t_comp,
        "temperature_re": t_re,
        "min_rel_prob": min_rel_prob,
        "re_threshold_tuning": re_thr_info,
        "train_cases": len(train_cases),
        "eval_cases": len(eval_cases),
        "test_cases": len(test_cases),
    }
    (run_dir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    from pipeline.finetune.phobert_extractor import TrainedBaselineExtractor

    extractor = TrainedBaselineExtractor(run_dir)
    eval_summary, eval_confs, eval_ok = _evaluate_cases_with_extractor(eval_cases, extractor)
    test_summary, _, _ = _evaluate_cases_with_extractor(test_cases, extractor)
    eval_oracle_re = _evaluate_oracle_entity_re(eval_cases, extractor.predict_relations_for_entities)
    test_oracle_re = _evaluate_oracle_entity_re(test_cases, extractor.predict_relations_for_entities)

    thr_info = select_fast_path_threshold(eval_confs, eval_ok, target_precision=0.92)
    calibration_report = {
        "ner_atomic": {"temperature": t_atom, "ece_before": round(ece_atom_before, 4), "ece_after": round(ece_atom_after, 4)},
        "ner_composite": {"temperature": t_comp, "ece_before": round(ece_comp_before, 4), "ece_after": round(ece_comp_after, 4)},
        "re": {"temperature": t_re, "ece_before": round(ece_re_before, 4), "ece_after": round(ece_re_after, 4)},
        "fast_path_threshold_selection": thr_info,
    }
    span_ceilings = {
        "train": evaluate_span_recovery(train_cases),
        "eval": evaluate_span_recovery(eval_cases),
        "test": evaluate_span_recovery(test_cases),
    }

    # 5. Huấn luyện & đánh giá Local PyTorch Neural (BiGRU + Focal Loss)
    neural_report = _train_and_eval_local_neural(
        train_cases,
        eval_cases,
        test_cases,
        re_vec=re_vec,
        lexicon=lexicon,
        neg_ratio=neg_ratio,
        seed=seed,
    )

    (run_dir / "calibration_metrics.json").write_text(json.dumps(calibration_report, ensure_ascii=False, indent=2), encoding="utf-8")
    (run_dir / "summary_eval.json").write_text(json.dumps(eval_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (run_dir / "summary_test.json").write_text(json.dumps(test_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (run_dir / "span_ceilings.json").write_text(json.dumps(span_ceilings, ensure_ascii=False, indent=2), encoding="utf-8")
    (run_dir / "neural_local_report.json").write_text(json.dumps(neural_report, ensure_ascii=False, indent=2), encoding="utf-8")
    (run_dir / "oracle_re_report.json").write_text(
        json.dumps({"eval": eval_oracle_re, "test": test_oracle_re}, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    return {
        "run_dir": str(run_dir),
        "metadata": metadata,
        "calibration": calibration_report,
        "span_ceilings": span_ceilings,
        "eval": {k: v for k, v in eval_summary.items() if k != "case_reports"},
        "test": {k: v for k, v in test_summary.items() if k != "case_reports"},
        "eval_oracle_entity_re": eval_oracle_re,
        "test_oracle_entity_re": test_oracle_re,
        "local_neural": neural_report,
    }


def _build_torch_models(backbone_name: str | None, *, smoke: bool = False):
    _ensure_torch_compat()
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer, RobertaConfig, RobertaModel

    class FocalLoss(nn.Module):
        def __init__(self, gamma: float = 2.0, weight=None) -> None:
            super().__init__()
            self.gamma = gamma
            self.weight = weight

        def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
            ce = F.cross_entropy(logits, targets, weight=self.weight, reduction="none")
            pt = torch.exp(-ce)
            return (((1.0 - pt) ** self.gamma) * ce).mean()

    class PhoBertDualLayerNER(nn.Module):
        def __init__(self, encoder: nn.Module, num_atomic: int, num_composite: int, dropout: float = 0.1) -> None:
            super().__init__()
            self.encoder = encoder
            hidden = encoder.config.hidden_size
            self.drop = nn.Dropout(dropout)
            self.head_atomic = nn.Linear(hidden, num_atomic)
            self.head_composite = nn.Linear(hidden, num_composite)
            self.crf_atomic_trans = nn.Parameter(torch.zeros(num_atomic, num_atomic))
            self.crf_composite_trans = nn.Parameter(torch.zeros(num_composite, num_composite))

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
            out = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            feat = self.drop(out)
            return self.head_atomic(feat), self.head_composite(feat)

    class PhoBertTypedMarkerRE(nn.Module):
        def __init__(self, encoder: nn.Module, num_labels: int, dropout: float = 0.1) -> None:
            super().__init__()
            self.encoder = encoder
            hidden = encoder.config.hidden_size
            self.drop = nn.Dropout(dropout)
            self.classifier = nn.Linear(hidden * 3, num_labels)

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            head_pos: torch.Tensor,
            tail_pos: torch.Tensor,
        ) -> torch.Tensor:
            seq = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            batch_idx = torch.arange(seq.size(0), device=seq.device)
            cls_vec = seq[:, 0, :]
            h_vec = seq[batch_idx, head_pos, :]
            t_vec = seq[batch_idx, tail_pos, :]
            pair_vec = self.drop(torch.cat([cls_vec, h_vec, t_vec], dim=-1))
            return self.classifier(pair_vec)

    if smoke:
        cfg_ner = RobertaConfig(
            vocab_size=256,
            hidden_size=64,
            num_hidden_layers=2,
            num_attention_heads=2,
            intermediate_size=128,
            max_position_embeddings=258,
        )
        cfg_re = RobertaConfig(
            vocab_size=256,
            hidden_size=64,
            num_hidden_layers=2,
            num_attention_heads=2,
            intermediate_size=128,
            max_position_embeddings=258,
        )
        ner_encoder = RobertaModel(cfg_ner)
        re_encoder = RobertaModel(cfg_re)
        tokenizer = None
    else:
        name = backbone_name or "vinai/phobert-base-v2"
        tokenizer = AutoTokenizer.from_pretrained(name, use_fast=False)
        ner_encoder = AutoModel.from_pretrained(name)
        re_encoder = AutoModel.from_pretrained(name)

    ner_model = PhoBertDualLayerNER(ner_encoder, len(ATOMIC_BIO_LABELS), len(COMPOSITE_BIO_LABELS))
    re_model = PhoBertTypedMarkerRE(re_encoder, len(RE_LABELS))
    return torch, nn, FocalLoss, tokenizer, ner_model, re_model


def run_smoke_torch(splits_dir: Path, out_dir: Path, *, seed: int = 42) -> dict[str, Any]:
    """Kiểm chứng đầy đủ PyTorch Dual-Layer Transformer NER + Focal-Loss RE + Temperature Scaling."""
    torch, nn, PureAdamW, FocalLoss, _, _ = _build_local_neural_components()
    torch.manual_seed(seed)

    class SmokeTransformerNER(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(256, 64, padding_idx=1)
            enc_layer = nn.TransformerEncoderLayer(d_model=64, nhead=2, dim_feedforward=128, batch_first=True)
            self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
            self.head_atomic = nn.Linear(64, len(ATOMIC_BIO_LABELS))
            self.head_composite = nn.Linear(64, len(COMPOSITE_BIO_LABELS))

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
            pad_mask = attention_mask == 0
            seq = self.encoder(self.emb(input_ids), src_key_padding_mask=pad_mask)
            return self.head_atomic(seq), self.head_composite(seq)

    class SmokeTransformerRE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(256, 64, padding_idx=1)
            enc_layer = nn.TransformerEncoderLayer(d_model=64, nhead=2, dim_feedforward=128, batch_first=True)
            self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
            self.classifier = nn.Linear(64 * 3, len(RE_LABELS))

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, hp: torch.Tensor, tp: torch.Tensor):
            pad_mask = attention_mask == 0
            seq = self.encoder(self.emb(input_ids), src_key_padding_mask=pad_mask)
            b = torch.arange(seq.size(0))
            return self.classifier(torch.cat([seq[:, 0, :], seq[b, hp, :], seq[b, tp, :]], dim=-1))

    ner_model = SmokeTransformerNER()
    re_model = SmokeTransformerRE()

    train_cases = load_jsonl(splits_dir / "train.jsonl")[:8]
    eval_cases = load_jsonl(splits_dir / "eval.jsonl")[:4]

    atom_id = {l: i for i, l in enumerate(ATOMIC_BIO_LABELS)}
    comp_id = {l: i for i, l in enumerate(COMPOSITE_BIO_LABELS)}

    def _hash_encode(words: list[str], max_len: int = 128) -> tuple[list[int], list[int]]:
        ids = [0] + [(sum(ord(ch) for ch in w) % 250) + 4 for w in words[: max_len - 2]] + [2]
        mask = [1] * len(ids)
        while len(ids) < max_len:
            ids.append(1)
            mask.append(0)
        return ids, mask

    ner_opt = PureAdamW(ner_model.parameters(), lr=1e-3)
    ner_loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
    ner_model.train()
    ner_losses: list[float] = []
    for case in train_cases:
        enc = encode_dual_layer_bio(case)
        words = [t.segmented for t in enc["tokens"]]
        ids, mask = _hash_encode(words, 128)
        n_tok = min(len(words), 126)
        ya = [-100] + [atom_id[enc["atomic_tags"][i]] for i in range(n_tok)] + [-100]
        yc = [-100] + [comp_id[enc["composite_tags"][i]] for i in range(n_tok)] + [-100]
        while len(ya) < 128:
            ya.append(-100)
            yc.append(-100)
        ner_opt.zero_grad()
        la, lc = ner_model(torch.tensor([ids]), torch.tensor([mask]))
        loss = ner_loss_fn(la.view(-1, len(ATOMIC_BIO_LABELS)), torch.tensor(ya)) + ner_loss_fn(
            lc.view(-1, len(COMPOSITE_BIO_LABELS)), torch.tensor(yc)
        )
        loss.backward()
        ner_opt.step()
        ner_losses.append(float(loss.item()))

    re_opt = PureAdamW(re_model.parameters(), lr=1e-3)
    focal = FocalLoss(gamma=2.0)
    re_model.train()
    re_losses: list[float] = []
    for case in train_cases:
        for ex in build_re_examples(case, is_train=True, neg_ratio=2.0, seed=seed)[:4]:
            words = ex["marked_text"].split()
            ids, mask = _hash_encode(words, 128)
            h_pos = min(127, next((i + 1 for i, w in enumerate(words[:126]) if w == "@"), 1))
            t_pos = min(127, next((i + 1 for i, w in enumerate(words[:126]) if w == "#"), 2))
            re_opt.zero_grad()
            logits = re_model(torch.tensor([ids]), torch.tensor([mask]), torch.tensor([h_pos]), torch.tensor([t_pos]))
            loss = focal(logits, torch.tensor([ex["label_id"]]))
            loss.backward()
            re_opt.step()
            re_losses.append(float(loss.item()))

    ner_model.eval()
    eval_logits_a, eval_targets_a = [], []
    with torch.no_grad():
        for case in eval_cases:
            enc = encode_dual_layer_bio(case)
            words = [t.segmented for t in enc["tokens"]]
            ids, mask = _hash_encode(words, 128)
            la, _ = ner_model(torch.tensor([ids]), torch.tensor([mask]))
            n_tok = min(len(words), 126)
            eval_logits_a.extend(la[0, 1 : 1 + n_tok].numpy().tolist())
            eval_targets_a.extend([atom_id[enc["atomic_tags"][i]] for i in range(n_tok)])

    t_smoke = fit_temperature(eval_logits_a, eval_targets_a)
    smoke_dir = out_dir / "smoke_torch"
    smoke_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "mode": "smoke-torch",
        "ner_steps": len(ner_losses),
        "re_steps": len(re_losses),
        "ner_loss_first": round(ner_losses[0], 4),
        "ner_loss_last": round(ner_losses[-1], 4),
        "re_loss_first": round(re_losses[0], 4),
        "re_loss_last": round(re_losses[-1], 4),
        "fitted_temperature_atomic": t_smoke,
    }
    (smoke_dir / "smoke_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def _word_to_subwords(tokenizer: Any, segmented_word: str) -> list[int]:
    ids = tokenizer.encode(segmented_word, add_special_tokens=False)
    return ids if ids else [tokenizer.unk_token_id]


def _encode_ner_windows(
    case: dict[str, Any],
    tokenizer: Any,
    word_segmenter: Any = None,
    max_len: int = 256,
) -> list[dict[str, Any]]:
    enc = encode_dual_layer_bio(case, word_segmenter=word_segmenter)
    tokens = enc["tokens"]
    atom_id = {l: i for i, l in enumerate(ATOMIC_BIO_LABELS)}
    comp_id = {l: i for i, l in enumerate(COMPOSITE_BIO_LABELS)}

    word_subwords = [_word_to_subwords(tokenizer, tok.segmented) for tok in tokens]
    budget = max_len - 2
    windows: list[dict[str, Any]] = []
    start_idx = 0
    while start_idx < len(tokens):
        cur_ids: list[int] = [tokenizer.cls_token_id]
        cur_atom: list[int] = [-100]
        cur_comp: list[int] = [-100]
        tok_positions: list[tuple[int, int]] = []
        idx = start_idx
        while idx < len(tokens):
            sw = word_subwords[idx]
            if len(cur_ids) - 1 + len(sw) > budget:
                break
            tok_positions.append((idx, len(cur_ids)))
            cur_ids.extend(sw)
            cur_atom.append(atom_id[enc["atomic_tags"][idx]])
            cur_comp.append(comp_id[enc["composite_tags"][idx]])
            for _ in sw[1:]:
                cur_atom.append(-100)
                cur_comp.append(-100)
            idx += 1
        if idx == start_idx:
            sw = word_subwords[idx][:budget]
            tok_positions.append((idx, len(cur_ids)))
            cur_ids.extend(sw)
            cur_atom.append(atom_id[enc["atomic_tags"][idx]])
            cur_comp.append(comp_id[enc["composite_tags"][idx]])
            for _ in sw[1:]:
                cur_atom.append(-100)
                cur_comp.append(-100)
            idx += 1

        cur_ids.append(tokenizer.sep_token_id)
        cur_atom.append(-100)
        cur_comp.append(-100)
        attn = [1] * len(cur_ids)
        pad_len = max_len - len(cur_ids)
        if pad_len > 0:
            cur_ids.extend([tokenizer.pad_token_id] * pad_len)
            attn.extend([0] * pad_len)
            cur_atom.extend([-100] * pad_len)
            cur_comp.extend([-100] * pad_len)

        windows.append({
            "input_ids": cur_ids,
            "attention_mask": attn,
            "atomic_labels": cur_atom,
            "composite_labels": cur_comp,
            "tok_positions": tok_positions,
        })
        if idx >= len(tokens):
            break
        start_idx = max(start_idx + 1, idx - 8)
    return windows


def _encode_re_input(marked_text: str, tokenizer: Any, max_len: int = 256) -> tuple[list[int], list[int], int, int]:
    words = marked_text.split()
    ids = [tokenizer.cls_token_id]
    h_pos = 0
    t_pos = 0
    for w in words:
        sw = _word_to_subwords(tokenizer, w)
        if len(ids) + len(sw) >= max_len - 1:
            break
        if w == "@" and h_pos == 0:
            h_pos = len(ids)
        if w == "#" and t_pos == 0:
            t_pos = len(ids)
        ids.extend(sw)
    ids.append(tokenizer.sep_token_id)
    attn = [1] * len(ids)
    pad_len = max_len - len(ids)
    if pad_len > 0:
        ids.extend([tokenizer.pad_token_id] * pad_len)
        attn.extend([0] * pad_len)
    return ids, attn, h_pos, t_pos


def _crf_token_nll(logits: Any, labels: Any, trans: Any, torch_mod: Any) -> Any:
    """Tính Negative Log-Likelihood CRF tuyến tính trên các vị trí token hợp lệ (bỏ qua -100)."""
    losses = []
    for b in range(logits.size(0)):
        valid = labels[b] != -100
        if int(valid.long().sum().item()) == 0:
            continue
        emit = logits[b][valid]  # [T, C]
        tags = labels[b][valid]  # [T]
        gold = emit[0, tags[0]]
        alpha = emit[0]
        for t in range(1, emit.size(0)):
            gold = gold + trans[tags[t - 1], tags[t]] + emit[t, tags[t]]
            alpha = torch_mod.logsumexp(alpha.unsqueeze(1) + trans, dim=0) + emit[t]
        partition = torch_mod.logsumexp(alpha, dim=0)
        losses.append(partition - gold)
    if not losses:
        return logits.sum() * 0.0
    return torch_mod.stack(losses).mean()


def run_phobert_training(
    splits_dir: Path,
    out_dir: Path,
    *,
    backbone: str = "vinai/phobert-base-v2",
    seeds: list[int] | None = None,
    ner_epochs: int = 10,
    re_epochs: int = 8,
    batch_size: int = 16,
    neg_ratio: float = 2.0,
    focal_gamma: float = 2.0,
    lr_ner: float = 3e-5,
    lr_re: float = 2e-5,
    use_crf: bool = True,
    use_gazetteer: bool = True,
    use_vncorenlp: bool = False,
    use_pyvi: bool = False,
    freeze_layers: int = 0,
    freeze_layers_ner: int | None = None,
    freeze_layers_re: int | None = None,
    select_re_by_f1: bool = False,
    use_tiered_re_threshold: bool = True,
    tail_count_cutoff: int = 30,
    max_located_in_char_dist: int = DEFAULT_MAX_LOCATED_IN_CHAR_DIST,
    export_onnx: bool = False,
) -> dict[str, Any]:
    """Chạy fine-tune đầy đủ `vinai/phobert-base-v2` (Dual-Layer NER + CRF + Gazetteer + Focal-Loss RE) trên Colab GPU."""
    from transformers import get_linear_schedule_with_warmup

    word_segmenter = None
    if use_vncorenlp:
        import py_vncorenlp  # type: ignore

        rdr_dir = out_dir / "vncorenlp_cache"
        rdr_dir.mkdir(parents=True, exist_ok=True)
        py_vncorenlp.download_model(save_dir=str(rdr_dir))
        seg_model = py_vncorenlp.VnCoreNLP(annotators=["wseg"], save_dir=str(rdr_dir))
        word_segmenter = lambda txt: [w for sent in seg_model.word_segment(txt) for w in sent.split()]
    elif use_pyvi:
        from pyvi import ViTokenizer  # type: ignore

        word_segmenter = lambda txt: ViTokenizer.tokenize(txt).split()

    train_cases = load_jsonl(splits_dir / "train.jsonl")
    eval_cases = load_jsonl(splits_dir / "eval.jsonl")
    test_cases = load_jsonl(splits_dir / "test.jsonl")

    seed_list = seeds or [42]
    all_seed_reports: list[dict[str, Any]] = []

    for seed in seed_list:
        torch, nn, FocalLoss, tokenizer, ner_model, re_model = _build_torch_models(backbone, smoke=False)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        ner_model.to(device)
        re_model.to(device)

        eff_freeze_ner = int(freeze_layers if freeze_layers_ner is None else freeze_layers_ner)
        eff_freeze_re = int(freeze_layers if freeze_layers_re is None else freeze_layers_re)
        for model_obj, n_freeze in ((ner_model, eff_freeze_ner), (re_model, eff_freeze_re)):
            if n_freeze > 0:
                enc = model_obj.encoder
                for p in enc.embeddings.parameters():
                    p.requires_grad = False
                for layer in enc.encoder.layer[:n_freeze]:
                    for p in layer.parameters():
                        p.requires_grad = False

        ner_train_wins = [w for c in train_cases for w in _encode_ner_windows(c, tokenizer, word_segmenter)]
        eval_wins = [w for c in eval_cases for w in _encode_ner_windows(c, tokenizer, word_segmenter)]
        ner_param_groups = [
            {"params": [p for p in ner_model.encoder.parameters() if p.requires_grad], "lr": lr_ner, "weight_decay": 0.01},
            {
                "params": [
                    *ner_model.head_atomic.parameters(),
                    *ner_model.head_composite.parameters(),
                    ner_model.crf_atomic_trans,
                    ner_model.crf_composite_trans,
                ],
                "lr": max(lr_ner * 15.0, 5e-4),
                "weight_decay": 0.0,
            },
        ]
        ner_opt = torch.optim.AdamW(ner_param_groups)
        total_ner_steps = max(1, (len(ner_train_wins) // batch_size + 1) * ner_epochs)
        ner_sched = get_linear_schedule_with_warmup(ner_opt, int(0.1 * total_ner_steps), total_ner_steps)

        # Class-weighted CE (O=1.0, entity tags=3.0) kết hợp Constrained BIO Viterbi Decoding ở tầng suy luận
        atom_w = torch.tensor([1.0] + [3.0] * (len(ATOMIC_BIO_LABELS) - 1), device=device)
        comp_w = torch.tensor([1.0] + [3.0] * (len(COMPOSITE_BIO_LABELS) - 1), device=device)
        ner_loss_atom = nn.CrossEntropyLoss(weight=atom_w, ignore_index=-100)
        ner_loss_comp = nn.CrossEntropyLoss(weight=comp_w, ignore_index=-100)
        use_amp = device == "cuda"
        scaler_ner = torch.amp.GradScaler("cuda", enabled=use_amp)

        best_ner_state = None
        best_ner_loss = float("inf")
        patience = 0
        for _epoch in range(ner_epochs):
            ner_model.train()
            random.shuffle(ner_train_wins)
            for i in range(0, len(ner_train_wins), batch_size):
                batch = ner_train_wins[i : i + batch_size]
                inp = torch.tensor([b["input_ids"] for b in batch], device=device)
                msk = torch.tensor([b["attention_mask"] for b in batch], device=device)
                ya = torch.tensor([b["atomic_labels"] for b in batch], device=device)
                yc = torch.tensor([b["composite_labels"] for b in batch], device=device)
                ner_opt.zero_grad()
                with torch.amp.autocast("cuda", enabled=use_amp):
                    la, lc = ner_model(inp, msk)
                    loss = ner_loss_atom(la.view(-1, len(ATOMIC_BIO_LABELS)), ya.view(-1)) + ner_loss_comp(
                        lc.view(-1, len(COMPOSITE_BIO_LABELS)), yc.view(-1)
                    )
                scaler_ner.scale(loss).backward()
                scaler_ner.unscale_(ner_opt)
                torch.nn.utils.clip_grad_norm_(ner_model.parameters(), 1.0)
                scaler_ner.step(ner_opt)
                scaler_ner.update()
                ner_sched.step()

            ner_model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for i in range(0, len(eval_wins), batch_size):
                    batch = eval_wins[i : i + batch_size]
                    inp = torch.tensor([b["input_ids"] for b in batch], device=device)
                    msk = torch.tensor([b["attention_mask"] for b in batch], device=device)
                    ya = torch.tensor([b["atomic_labels"] for b in batch], device=device)
                    yc = torch.tensor([b["composite_labels"] for b in batch], device=device)
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        la, lc = ner_model(inp, msk)
                        l_val = ner_loss_atom(la.view(-1, len(ATOMIC_BIO_LABELS)), ya.view(-1)) + ner_loss_comp(
                            lc.view(-1, len(COMPOSITE_BIO_LABELS)), yc.view(-1)
                        )
                    val_loss += float(l_val.item()) * len(batch)
            val_loss /= max(1, len(eval_wins))
            print(f"[PhoBERT seed={seed}] NER epoch {_epoch + 1}/{ner_epochs} val_loss={val_loss:.4f}", flush=True)
            if val_loss < best_ner_loss:
                best_ner_loss = val_loss
                best_ner_state = {k: v.cpu().clone() for k, v in ner_model.state_dict().items()}
                patience = 0
            else:
                patience += 1
                if patience >= 4:
                    break
        if best_ner_state is not None:
            ner_model.load_state_dict(best_ner_state)
            ner_model.to(device)

        re_train_ex = [
            ex
            for c in train_cases
            for ex in build_re_examples(
                c,
                is_train=True,
                neg_ratio=neg_ratio,
                seed=seed,
                noisy_span_aug=True,
                max_located_in_char_dist=max_located_in_char_dist,
            )
        ]
        re_eval_ex = [
            ex
            for c in eval_cases
            for ex in build_re_examples(
                c,
                is_train=False,
                max_located_in_char_dist=max_located_in_char_dist,
            )
        ]
        # Pre-encode toàn bộ RE examples 1 lần để tăng tốc gấp 10 lần trên GPU
        re_train_enc = [(*_encode_re_input(b["marked_text"], tokenizer), b["label_id"]) for b in re_train_ex]
        re_eval_enc = [(*_encode_re_input(b["marked_text"], tokenizer), b["label_id"]) for b in re_eval_ex]

        re_param_groups = [
            {"params": [p for p in re_model.encoder.parameters() if p.requires_grad], "lr": lr_re, "weight_decay": 0.01},
            {"params": list(re_model.classifier.parameters()), "lr": max(lr_re * 15.0, 4e-4), "weight_decay": 0.0},
        ]
        re_opt = torch.optim.AdamW(re_param_groups)
        total_re_steps = max(1, (len(re_train_enc) // batch_size + 1) * re_epochs)
        re_sched = get_linear_schedule_with_warmup(re_opt, int(0.1 * total_re_steps), total_re_steps)
        focal = FocalLoss(gamma=focal_gamma)
        scaler_re = torch.amp.GradScaler("cuda", enabled=use_amp)

        best_re_state = None
        best_re_loss = float("inf")
        best_re_f1 = -1.0
        patience = 0
        for _epoch in range(re_epochs):
            re_model.train()
            random.shuffle(re_train_enc)
            for i in range(0, len(re_train_enc), batch_size):
                batch = re_train_enc[i : i + batch_size]
                inp = torch.tensor([e[0] for e in batch], device=device)
                msk = torch.tensor([e[1] for e in batch], device=device)
                hp = torch.tensor([e[2] for e in batch], device=device)
                tp = torch.tensor([e[3] for e in batch], device=device)
                lbl = torch.tensor([e[4] for e in batch], device=device)
                re_opt.zero_grad()
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = re_model(inp, msk, hp, tp)
                    loss = focal(logits, lbl)
                scaler_re.scale(loss).backward()
                scaler_re.unscale_(re_opt)
                torch.nn.utils.clip_grad_norm_(re_model.parameters(), 1.0)
                scaler_re.step(re_opt)
                scaler_re.update()
                re_sched.step()

            re_model.eval()
            val_loss = 0.0
            tp_re = fp_re = fn_re = 0
            with torch.no_grad():
                for i in range(0, len(re_eval_enc), batch_size):
                    batch = re_eval_enc[i : i + batch_size]
                    inp = torch.tensor([e[0] for e in batch], device=device)
                    msk = torch.tensor([e[1] for e in batch], device=device)
                    hp = torch.tensor([e[2] for e in batch], device=device)
                    tp = torch.tensor([e[3] for e in batch], device=device)
                    lbl = torch.tensor([e[4] for e in batch], device=device)
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        logits = re_model(inp, msk, hp, tp)
                        val_loss += float(focal(logits, lbl).item()) * len(batch)
                    preds = torch.argmax(logits, dim=-1).cpu().tolist()
                    golds = lbl.cpu().tolist()
                    for p_id, g_id in zip(preds, golds):
                        if p_id > 0 and g_id > 0:
                            if p_id == g_id:
                                tp_re += 1
                            else:
                                fp_re += 1
                                fn_re += 1
                        elif p_id > 0 and g_id == 0:
                            fp_re += 1
                        elif p_id == 0 and g_id > 0:
                            fn_re += 1
            val_loss /= max(1, len(re_eval_enc))
            prec_re = tp_re / (tp_re + fp_re) if (tp_re + fp_re) else 0.0
            rec_re = tp_re / (tp_re + fn_re) if (tp_re + fn_re) else 0.0
            val_pos_f1 = (2 * prec_re * rec_re / (prec_re + rec_re)) if (prec_re + rec_re) else 0.0
            print(f"[PhoBERT seed={seed}] RE  epoch {_epoch + 1}/{re_epochs} val_loss={val_loss:.4f} val_pos_f1={val_pos_f1*100:.2f}%", flush=True)
            improved = (val_pos_f1 > best_re_f1) if select_re_by_f1 else (val_loss < best_re_loss)
            if improved:
                best_re_loss = val_loss
                best_re_f1 = val_pos_f1
                best_re_state = {k: v.cpu().clone() for k, v in re_model.state_dict().items()}
                patience = 0
            else:
                patience += 1
                if patience >= 4:
                    break
        if best_re_state is not None:
            re_model.load_state_dict(best_re_state)
            re_model.to(device)

        ner_model.eval()
        eval_wins = [w for c in eval_cases for w in _encode_ner_windows(c, tokenizer, word_segmenter)]
        logits_a_all, targets_a_all, logits_c_all, targets_c_all = [], [], [], []
        with torch.no_grad():
            for w in eval_wins:
                inp = torch.tensor([w["input_ids"]], device=device)
                msk = torch.tensor([w["attention_mask"]], device=device)
                la, lc = ner_model(inp, msk)
                la_np = la[0].cpu().numpy()
                lc_np = lc[0].cpu().numpy()
                for _idx_tok, sw_pos in w["tok_positions"]:
                    if w["atomic_labels"][sw_pos] != -100:
                        logits_a_all.append(la_np[sw_pos])
                        targets_a_all.append(w["atomic_labels"][sw_pos])
                        logits_c_all.append(lc_np[sw_pos])
                        targets_c_all.append(w["composite_labels"][sw_pos])

        t_atom = fit_temperature(logits_a_all, targets_a_all)
        t_comp = fit_temperature(logits_c_all, targets_c_all)

        re_model.eval()
        logits_re_eval, targets_re_eval = [], []
        with torch.no_grad():
            for i in range(0, len(re_eval_enc), batch_size * 2):
                batch = re_eval_enc[i : i + batch_size * 2]
                inp = torch.tensor([e[0] for e in batch], device=device)
                msk = torch.tensor([e[1] for e in batch], device=device)
                hp = torch.tensor([e[2] for e in batch], device=device)
                tp = torch.tensor([e[3] for e in batch], device=device)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits_re_eval.extend(re_model(inp, msk, hp, tp).float().cpu().numpy().tolist())
                targets_re_eval.extend([e[4] for e in batch])

        t_re = fit_temperature(logits_re_eval, targets_re_eval)
        probs_re_eval = softmax_logits(logits_re_eval, t_re)
        ece_re_before = expected_calibration_error(softmax_logits(logits_re_eval, 1.0), targets_re_eval)
        ece_re_after = expected_calibration_error(probs_re_eval, targets_re_eval)
        if use_tiered_re_threshold:
            train_re_counts = Counter(int(ex["label_id"]) for ex in re_train_ex if int(ex["label_id"]) > 0)
            re_thr_info = fit_re_tiered_thresholds(
                probs_re_eval,
                targets_re_eval,
                train_label_counts=dict(train_re_counts),
                tail_count_cutoff=tail_count_cutoff,
                no_rel_index=0,
            )
            min_rel_prob = float(re_thr_info["min_rel_prob"])
            min_tail_rel_prob = float(re_thr_info["min_tail_rel_prob"])
            tail_class_ids = list(re_thr_info["tail_class_ids"])
        else:
            re_thr_info = fit_re_rejection_threshold(probs_re_eval, targets_re_eval, no_rel_index=0)
            min_rel_prob = float(re_thr_info["min_rel_prob"])
            min_tail_rel_prob = None
            tail_class_ids = []

        seed_dir = out_dir / f"phobert_seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        tokenizer.save_pretrained(seed_dir / "tokenizer")
        torch.save(ner_model.state_dict(), seed_dir / "ner_model.pt")
        torch.save(re_model.state_dict(), seed_dir / "re_model.pt")
        meta = {
            "mode": "phobert",
            "backbone": backbone,
            "seed": seed,
            "use_crf": use_crf,
            "use_gazetteer": use_gazetteer,
            "freeze_layers_ner": eff_freeze_ner,
            "freeze_layers_re": eff_freeze_re,
            "max_located_in_char_dist": int(max_located_in_char_dist),
            "temperature_ner_atomic": t_atom,
            "temperature_ner_composite": t_comp,
            "temperature_re": t_re,
            "min_rel_prob": min_rel_prob,
            "min_tail_rel_prob": min_tail_rel_prob,
            "tail_class_ids": tail_class_ids,
            "re_threshold_tuning": re_thr_info,
            "ece_re_before": round(ece_re_before, 4),
            "ece_re_after": round(ece_re_after, 4),
        }
        (seed_dir / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

        if export_onnx:
            try:
                dummy_inp = torch.zeros((1, 256), dtype=torch.long, device="cpu")
                dummy_msk = torch.ones((1, 256), dtype=torch.long, device="cpu")
                ner_model.cpu().eval()
                export_kwargs = {
                    "input_names": ["input_ids", "attention_mask"],
                    "output_names": ["logits_atomic", "logits_composite"],
                    "dynamic_axes": {"input_ids": {0: "batch"}, "attention_mask": {0: "batch"}},
                    "opset_version": 14,
                }
                try:
                    torch.onnx.export(ner_model, (dummy_inp, dummy_msk), str(seed_dir / "ner_model.onnx"), dynamo=False, **export_kwargs)
                except TypeError:
                    torch.onnx.export(ner_model, (dummy_inp, dummy_msk), str(seed_dir / "ner_model.onnx"), **export_kwargs)
            except Exception as onnx_exc:
                print(f"[PhoBERT seed={seed}] Cảnh báo bỏ qua ONNX export: {onnx_exc}", flush=True)
            ner_model.to(device).eval()

        db_validator = None
        if use_gazetteer:
            try:
                from pipeline.finetune.kb_prior_branch import PreRecognitionDBValidator

                db_validator = PreRecognitionDBValidator(train_cases, include_pg_catalogs=True)
            except Exception:
                db_validator = None

        class _LoadedPhoBert:
            def extract(self, text: str) -> LocalExtractionCandidate:
                return _infer_with_loaded_phobert(
                    ner_model,
                    re_model,
                    tokenizer,
                    meta,
                    text,
                    device=device,
                    word_segmenter=word_segmenter,
                    db_validator=db_validator,
                    torch_mod=torch,
                )

            def predict_re_on_gold_entities(self, text: str, gold_entities: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[float]]:
                from pipeline.finetune.dataset_prep import render_typed_marker_text

                preds: list[dict[str, Any]] = []
                confs: list[float] = []
                if len(gold_entities) < 2:
                    return preds, confs
                max_loc_dist = int(meta.get("max_located_in_char_dist", DEFAULT_MAX_LOCATED_IN_CHAR_DIST))
                tail_ids_set = set(meta.get("tail_class_ids") or []) or None
                min_tail_prob = meta.get("min_tail_rel_prob")
                cands = []
                for h in gold_entities:
                    for t in gold_entities:
                        if is_valid_re_candidate_pair(text, h, t, max_located_in_char_dist=max_loc_dist):
                            cands.append((h, t, h["local_id"], t["local_id"], render_typed_marker_text(text, h, t)))
                with torch.no_grad():
                    for h_ent, t_ent, h_id, t_id, marked in cands:
                        ids, msk, hp, tp = _encode_re_input(marked, tokenizer)
                        logits = re_model(
                            torch.tensor([ids], device=device),
                            torch.tensor([msk], device=device),
                            torch.tensor([hp], device=device),
                            torch.tensor([tp], device=device),
                        ).cpu().numpy().astype(np.float64)
                        if db_validator is not None:
                            logits[0] += db_validator.prior_logit_bonus(text, h_ent, t_ent)
                        probs = softmax_logits(logits, meta.get("temperature_re", 1.0))[0]
                        cls_id, conf = apply_re_rejection_threshold(
                            probs,
                            min_rel_prob=float(meta.get("min_rel_prob", 0.35)),
                            tail_class_ids=tail_ids_set,
                            min_tail_rel_prob=min_tail_prob,
                        )
                        confs.append(conf)
                        preds.append({"head_local_id": h_id, "tail_local_id": t_id, "label": RE_LABELS[cls_id], "confidence": conf})
                return preds, confs

        loaded_ext = _LoadedPhoBert()
        # Đo thêm PhoBERT Model-Only (không dùng DB Pre-Validator) để đối chiếu đóng góp thật của PhoBERT
        class _LoadedPhoBertModelOnly:
            def extract(self, text: str) -> LocalExtractionCandidate:
                return _infer_with_loaded_phobert(
                    ner_model,
                    re_model,
                    tokenizer,
                    {**meta, "use_gazetteer": False},
                    text,
                    device=device,
                    word_segmenter=word_segmenter,
                    db_validator=None,
                    torch_mod=torch,
                )

        model_only_test, _, _ = _evaluate_cases_with_extractor(test_cases, _LoadedPhoBertModelOnly())
        eval_sum, eval_confs, eval_ok = _evaluate_cases_with_extractor(eval_cases, loaded_ext)
        test_sum, _, _ = _evaluate_cases_with_extractor(test_cases, loaded_ext)
        oracle_re_eval = _evaluate_oracle_entity_re(eval_cases, loaded_ext.predict_re_on_gold_entities)
        oracle_re_test = _evaluate_oracle_entity_re(test_cases, loaded_ext.predict_re_on_gold_entities)
        thr = select_fast_path_threshold(eval_confs, eval_ok, target_precision=0.92)
        (seed_dir / "summary_eval.json").write_text(json.dumps(eval_sum, ensure_ascii=False, indent=2), encoding="utf-8")
        (seed_dir / "summary_test.json").write_text(json.dumps(test_sum, ensure_ascii=False, indent=2), encoding="utf-8")
        (seed_dir / "summary_model_only_test.json").write_text(json.dumps(model_only_test, ensure_ascii=False, indent=2), encoding="utf-8")
        (seed_dir / "oracle_re_report.json").write_text(
            json.dumps({"eval": oracle_re_eval, "test": oracle_re_test}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(
            f"[PhoBERT seed={seed}] DONE -> "
            f"PurePhoBERT Test NER Strict={model_only_test['ner_strict_f1']*100:.2f}% Relaxed={model_only_test['ner_relaxed_f1']*100:.2f}% E2E_RE={model_only_test['re_micro_f1']*100:.2f}% | "
            f"+DB Test NER Strict={test_sum['ner_strict_f1']*100:.2f}% Relaxed={test_sum['ner_relaxed_f1']*100:.2f}% E2E_RE={test_sum['re_micro_f1']*100:.2f}% | "
            f"Oracle RE Test Micro={oracle_re_test['re_micro_f1']*100:.2f}% Macro={oracle_re_test['re_macro_f1']*100:.2f}% "
            f"Halluc={oracle_re_test['hallucination_rate']*100:.2f}%",
            flush=True,
        )
        all_seed_reports.append({
            "seed": seed,
            "metadata": meta,
            "fast_path_threshold": thr,
            "model_only_test": {k: v for k, v in model_only_test.items() if k != "case_reports"},
            "eval": {k: v for k, v in eval_sum.items() if k != "case_reports"},
            "test": {k: v for k, v in test_sum.items() if k != "case_reports"},
            "oracle_re_eval": {k: v for k, v in oracle_re_eval.items() if k != "case_reports"},
            "oracle_re_test": {k: v for k, v in oracle_re_test.items() if k != "case_reports"},
        })

    def _agg_seeds(split_key: str, metric: str) -> dict[str, float]:
        vals = [float(r[split_key][metric]) for r in all_seed_reports]
        return {
            "mean": round(statistics.mean(vals), 4),
            "std": round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0,
        }

    final_summary = {
        "backbone": backbone,
        "seeds": seed_list,
        "runs": all_seed_reports,
        "test_aggregate": {
            "ner_strict_f1": _agg_seeds("test", "ner_strict_f1"),
            "ner_relaxed_f1": _agg_seeds("test", "ner_relaxed_f1"),
            "re_micro_f1": _agg_seeds("test", "re_micro_f1"),
            "re_macro_f1": _agg_seeds("test", "re_macro_f1"),
            "schema_conformance_rate": _agg_seeds("test", "schema_conformance_rate"),
        },
    }
    (out_dir / "phobert_multi_seed_report.json").write_text(
        json.dumps(final_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return final_summary


def _infer_with_loaded_phobert(
    ner_model: Any,
    re_model: Any,
    tokenizer: Any,
    meta: dict[str, Any],
    text: str,
    *,
    device: str = "cpu",
    word_segmenter: Any = None,
    db_validator: Any = None,
    torch_mod: Any = None,
) -> LocalExtractionCandidate:
    """Suy luận nhanh bằng các model PhoBERT đã nạp sẵn trên GPU/CPU (không reload đĩa)."""
    torch = torch_mod
    if torch is None:
        import torch  # type: ignore

    tokens = tokenize_with_offsets(text, word_segmenter=word_segmenter)
    if not tokens:
        return LocalExtractionCandidate(0.0, [], collect_hard_flags(text, []), {"entities": [], "relations": []})

    dummy_case = {"case_id": "infer", "text": text, "entities": []}
    wins = _encode_ner_windows(dummy_case, tokenizer, word_segmenter=word_segmenter)
    best_a_probs: dict[int, np.ndarray] = {}
    best_c_probs: dict[int, np.ndarray] = {}
    best_a_conf: dict[int, float] = {}
    best_c_conf: dict[int, float] = {}

    with torch.no_grad():
        for w in wins:
            la, lc = ner_model(
                torch.tensor([w["input_ids"]], device=device),
                torch.tensor([w["attention_mask"]], device=device),
            )
            pa = softmax_logits(la[0].cpu().numpy(), meta.get("temperature_ner_atomic", 1.0))
            pc = softmax_logits(lc[0].cpu().numpy(), meta.get("temperature_ner_composite", 1.0))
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
    if db_validator is not None:
        entities = db_validator.merge_prevalidated_entities(text, entities)
    elif meta.get("use_gazetteer", True):
        entities = apply_gazetteer_postprocessing(text, entities)

    rel_preds: list[dict[str, Any]] = []
    rel_confs: list[float] = []
    if len(entities) >= 2:
        from pipeline.finetune.dataset_prep import render_typed_marker_text

        max_loc_dist = int(meta.get("max_located_in_char_dist", DEFAULT_MAX_LOCATED_IN_CHAR_DIST))
        tail_ids_set = set(meta.get("tail_class_ids") or []) or None
        min_tail_prob = meta.get("min_tail_rel_prob")
        cands = []
        for h in entities:
            for t in entities:
                if is_valid_re_candidate_pair(text, h, t, max_located_in_char_dist=max_loc_dist):
                    cands.append((h, t, h["local_id"], t["local_id"], render_typed_marker_text(text, h, t)))
        with torch.no_grad():
            for h_ent, t_ent, h_id, t_id, marked in cands:
                ids, msk, hp, tp = _encode_re_input(marked, tokenizer)
                logits = re_model(
                    torch.tensor([ids], device=device),
                    torch.tensor([msk], device=device),
                    torch.tensor([hp], device=device),
                    torch.tensor([tp], device=device),
                ).cpu().numpy().astype(np.float64)
                if db_validator is not None:
                    logits[0] += db_validator.prior_logit_bonus(text, h_ent, t_ent)
                probs = softmax_logits(logits, meta.get("temperature_re", 1.0))[0]
                cls_id, conf = apply_re_rejection_threshold(
                    probs,
                    min_rel_prob=float(meta.get("min_rel_prob", 0.35)),
                    tail_class_ids=tail_ids_set,
                    min_tail_rel_prob=min_tail_prob,
                )
                rel_confs.append(conf)
                rel_preds.append({"head_local_id": h_id, "tail_local_id": t_id, "label": RE_LABELS[cls_id], "confidence": conf})

    payload = build_extraction_payload(text, entities, rel_preds)
    proposed = [r["relation_type"] for r in payload["relations"]]
    all_confs = [float(e["confidence"]) for e in entities] + rel_confs
    chunk_conf = min(all_confs) if all_confs else 0.0
    return LocalExtractionCandidate(
        confidence=round(chunk_conf, 4),
        proposed_relation_types=proposed,
        hard_flags=collect_hard_flags(text, proposed),
        raw_payload=payload,
    )


def infer_phobert_checkpoint(
    checkpoint_dir: Path,
    text: str,
    *,
    device: str = "cpu",
    word_segmenter: Any = None,
    use_gazetteer: bool | None = None,
) -> LocalExtractionCandidate:
    """Suy luận một đoạn sử liệu từ checkpoint PhoBERT đã train trên Colab."""
    from transformers import AutoTokenizer

    checkpoint_dir = Path(checkpoint_dir)
    meta = json.loads((checkpoint_dir / "metadata.json").read_text(encoding="utf-8"))
    effective_gazetteer = meta.get("use_gazetteer", True) if use_gazetteer is None else use_gazetteer
    meta = {**meta, "use_gazetteer": effective_gazetteer}
    torch, _, _, _, ner_model, re_model = _build_torch_models(meta["backbone"], smoke=False)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir / "tokenizer", use_fast=False)
    ner_model.load_state_dict(torch.load(checkpoint_dir / "ner_model.pt", map_location=device))
    re_model.load_state_dict(torch.load(checkpoint_dir / "re_model.pt", map_location=device))
    ner_model.to(device).eval()
    re_model.to(device).eval()

    db_validator = None
    if effective_gazetteer:
        try:
            from pipeline.finetune.kb_prior_branch import PreRecognitionDBValidator

            train_p = DEFAULT_SPLITS_DIR / "train.jsonl"
            db_cases = load_jsonl(train_p) if train_p.is_file() else []
            db_validator = PreRecognitionDBValidator(db_cases, include_pg_catalogs=True)
        except Exception:
            db_validator = None

    return _infer_with_loaded_phobert(
        ner_model,
        re_model,
        tokenizer,
        meta,
        text,
        device=device,
        word_segmenter=word_segmenter,
        db_validator=db_validator,
        torch_mod=torch,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Huấn luyện và đánh giá luồng fine-tune PhoBERT")
    parser.add_argument("--mode", choices=["local-baseline", "smoke-torch", "phobert"], default="local-baseline")
    parser.add_argument("--splits-dir", type=Path, default=DEFAULT_SPLITS_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--backbone", default="vinai/phobert-base-v2")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--ner-epochs", type=int, default=10)
    parser.add_argument("--re-epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--neg-ratio", type=float, default=2.0)
    parser.add_argument("--use-crf", action="store_true", default=True)
    parser.add_argument("--no-crf", action="store_true")
    parser.add_argument("--use-gazetteer", action="store_true", default=True)
    parser.add_argument("--no-gazetteer", action="store_true")
    parser.add_argument("--noisy-span-aug", action="store_true", default=True)
    parser.add_argument("--tune-re-threshold", action="store_true", default=True)
    parser.add_argument("--use-vncorenlp", action="store_true")
    parser.add_argument("--freeze-layers-ner", type=int, default=0)
    parser.add_argument("--freeze-layers-re", type=int, default=6)
    parser.add_argument("--export-onnx", action="store_true")
    args = parser.parse_args(argv)

    if args.mode == "local-baseline":
        res = run_local_baseline(args.splits_dir, args.out_dir, neg_ratio=args.neg_ratio, seed=args.seeds[0])
    elif args.mode == "smoke-torch":
        res = run_smoke_torch(args.splits_dir, args.out_dir, seed=args.seeds[0])
    else:
        res = run_phobert_training(
            args.splits_dir,
            args.out_dir,
            backbone=args.backbone,
            seeds=args.seeds,
            ner_epochs=args.ner_epochs,
            re_epochs=args.re_epochs,
            batch_size=args.batch_size,
            neg_ratio=args.neg_ratio,
            use_crf=not args.no_crf,
            use_gazetteer=not args.no_gazetteer,
            use_vncorenlp=args.use_vncorenlp,
            freeze_layers_ner=args.freeze_layers_ner,
            freeze_layers_re=args.freeze_layers_re,
            export_onnx=args.export_onnx,
        )

    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
