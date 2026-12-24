# -*- coding: utf-8 -*-
"""Hiệu chuẩn xác suất (Temperature Scaling), tính ECE và chọn ngưỡng nhánh nhanh."""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def softmax_logits(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    if temperature <= 0:
        raise ValueError("temperature phải > 0")
    scaled = np.asarray(logits, dtype=np.float64) / float(temperature)
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def nll_loss(logits: np.ndarray, labels: np.ndarray, temperature: float = 1.0) -> float:
    probs = softmax_logits(logits, temperature=temperature)
    idx = np.arange(len(labels))
    chosen = np.clip(probs[idx, labels], 1e-12, 1.0)
    return float(-np.mean(np.log(chosen)))


def fit_temperature(
    logits: Sequence[Sequence[float]] | np.ndarray,
    labels: Sequence[int] | np.ndarray,
    *,
    min_t: float = 0.25,
    max_t: float = 5.0,
) -> float:
    """Tìm nhiệt độ T > 0 tối ưu NLL trên tập eval (Guo et al., ICML 2017)."""
    arr_logits = np.asarray(logits, dtype=np.float64)
    arr_labels = np.asarray(labels, dtype=np.int64)
    if len(arr_labels) == 0:
        return 1.0

    # Grid search thô + tinh chỉnh vàng (golden-section / local grid) không phụ thuộc scipy/torch
    best_t = 1.0
    best_loss = nll_loss(arr_logits, arr_labels, 1.0)
    for t in np.linspace(min_t, max_t, 96):
        loss = nll_loss(arr_logits, arr_labels, float(t))
        if loss < best_loss:
            best_loss = loss
            best_t = float(t)

    low = max(min_t, best_t - 0.1)
    high = min(max_t, best_t + 0.1)
    for t in np.linspace(low, high, 81):
        loss = nll_loss(arr_logits, arr_labels, float(t))
        if loss < best_loss:
            best_loss = loss
            best_t = float(t)
    return round(best_t, 4)


def expected_calibration_error(
    probs: Sequence[Sequence[float]] | np.ndarray,
    labels: Sequence[int] | np.ndarray,
    *,
    n_bins: int = 10,
) -> float:
    """Tính ECE (Expected Calibration Error) theo Guo et al. (ICML 2017)."""
    arr_probs = np.asarray(probs, dtype=np.float64)
    arr_labels = np.asarray(labels, dtype=np.int64)
    if len(arr_labels) == 0:
        return 0.0

    confidences = np.max(arr_probs, axis=-1)
    preds = np.argmax(arr_probs, axis=-1)
    accuracies = (preds == arr_labels).astype(np.float64)

    ece = 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    total = float(len(arr_labels))
    for idx in range(n_bins):
        low, high = bins[idx], bins[idx + 1]
        if idx == 0:
            mask = (confidences >= low) & (confidences <= high)
        else:
            mask = (confidences > low) & (confidences <= high)
        count = int(np.sum(mask))
        if count == 0:
            continue
        bin_acc = float(np.mean(accuracies[mask]))
        bin_conf = float(np.mean(confidences[mask]))
        ece += (count / total) * abs(bin_acc - bin_conf)
    return float(ece)


def select_fast_path_threshold(
    chunk_confidences: Sequence[float],
    chunk_correctness: Sequence[bool],
    *,
    target_precision: float = 0.92,
    min_threshold: float = 0.50,
    default_threshold: float = 0.85,
) -> dict[str, float | int | bool]:
    """Chọn ngưỡng nhánh nhanh thấp nhất sao cho precision đạt >= target_precision trên eval."""
    if not chunk_confidences or len(chunk_confidences) != len(chunk_correctness):
        return {
            "threshold": default_threshold,
            "precision": 0.0,
            "coverage": 0.0,
            "supported_chunks": 0,
            "target_met": False,
        }

    candidates = sorted({round(float(c), 4) for c in chunk_confidences if float(c) >= min_threshold})
    if default_threshold not in candidates:
        candidates.append(default_threshold)
        candidates.sort()

    n = len(chunk_confidences)
    for thr in candidates:
        selected = [bool(ok) for c, ok in zip(chunk_confidences, chunk_correctness) if float(c) >= thr]
        if not selected:
            continue
        prec = sum(1 for ok in selected if ok) / len(selected)
        if prec >= target_precision:
            return {
                "threshold": float(thr),
                "precision": float(prec),
                "coverage": len(selected) / n,
                "supported_chunks": len(selected),
                "target_met": True,
            }

    return {
        "threshold": default_threshold,
        "precision": 0.0,
        "coverage": 0.0,
        "supported_chunks": 0,
        "target_met": False,
    }


def apply_re_rejection_threshold(
    probs_row: Sequence[float] | np.ndarray,
    min_rel_prob: float = 0.35,
    *,
    tail_class_ids: Sequence[int] | set[int] | None = None,
    min_tail_rel_prob: float | None = None,
) -> tuple[int, float]:
    """Quy tắc quyết định RE có ngưỡng từ chối NO_RELATION (lớp 0), hỗ trợ 2 bậc ngưỡng head/tail.

    Chỉ dự đoán quan hệ dương c+ > 0 khi P(c+) >= threshold(c+) và P(c+) > P(NO_RELATION).
    """
    arr = np.asarray(probs_row, dtype=np.float64)
    if arr.size <= 1:
        return 0, float(arr[0]) if arr.size == 1 else 0.0
    p0 = float(arr[0])
    pos_idx = int(np.argmax(arr[1:])) + 1
    p_pos = float(arr[pos_idx])
    thr = float(min_rel_prob)
    if tail_class_ids is not None and min_tail_rel_prob is not None and pos_idx in tail_class_ids:
        thr = float(min_tail_rel_prob)
    if p_pos >= thr and p_pos > p0:
        return pos_idx, p_pos
    return 0, p0


def fit_re_tiered_thresholds(
    probs: Sequence[Sequence[float]] | np.ndarray,
    labels: Sequence[int] | np.ndarray,
    *,
    train_label_counts: dict[int, int] | None = None,
    tail_count_cutoff: int = 30,
    no_rel_index: int = 0,
    head_min: float = 0.35,
    head_max: float = 0.85,
    tail_min: float = 0.20,
    tail_max: float = 0.65,
) -> dict[str, object]:
    """Tối ưu 2 ngưỡng phân tầng (tau_head, tau_tail) cho RE dài đuôi trên tập eval (rút gọn từ ATLOP).

    Tối đa hóa 0.5 * micro_pos_f1 + 0.5 * macro_pos_f1 trên tập eval để giữ Precision cao ở lớp phổ biến
    đồng thời khôi phục Recall cho các lớp hiếm (train_count < tail_count_cutoff).
    """
    arr_probs = np.asarray(probs, dtype=np.float64)
    arr_labels = np.asarray(labels, dtype=np.int64)
    if len(arr_labels) == 0 or arr_probs.ndim != 2 or arr_probs.shape[1] <= 1:
        return {
            "min_rel_prob": 0.35,
            "min_tail_rel_prob": 0.30,
            "tail_class_ids": [],
            "tail_count_cutoff": int(tail_count_cutoff),
            "eval_pos_f1": 0.0,
            "eval_pos_macro_f1": 0.0,
            "eval_pos_precision": 0.0,
            "eval_pos_recall": 0.0,
        }

    num_classes = arr_probs.shape[1]
    if no_rel_index != 0:
        cols = [no_rel_index] + [c for c in range(num_classes) if c != no_rel_index]
        col_map = {old_c: new_c for new_c, old_c in enumerate(cols)}
        arr_probs = arr_probs[:, cols]
        arr_labels = np.array([col_map.get(int(y), 0) for y in arr_labels], dtype=np.int64)
        if train_label_counts is not None:
            train_label_counts = {col_map.get(int(k), 0): v for k, v in train_label_counts.items()}

    counts = train_label_counts or {}
    tail_ids = sorted(cid for cid in range(1, num_classes) if int(counts.get(cid, 0)) < int(tail_count_cutoff))
    tail_mask_by_class = np.zeros(num_classes, dtype=bool)
    for cid in tail_ids:
        tail_mask_by_class[cid] = True

    p0_vec = arr_probs[:, 0]
    pos_best_idx = np.argmax(arr_probs[:, 1:], axis=-1) + 1
    pos_best_prob = np.max(arr_probs[:, 1:], axis=-1)
    is_tail_pred = tail_mask_by_class[pos_best_idx]

    eval_pos_classes = sorted({int(y) for y in arr_labels if int(y) > 0})

    best_score = -1.0
    best_head_thr = 0.50
    best_tail_thr = 0.35
    best_micro_f1 = 0.0
    best_macro_f1 = 0.0
    best_p = 0.0
    best_r = 0.0

    head_grid = np.linspace(head_min, head_max, 26)
    tail_grid = np.linspace(tail_min, tail_max, 23)

    for h_thr in head_grid:
        for t_thr in tail_grid:
            if t_thr > h_thr + 1e-9:
                continue
            eff_thr = np.where(is_tail_pred, float(t_thr), float(h_thr))
            pred_pos = (pos_best_prob >= eff_thr) & (pos_best_prob > p0_vec)
            preds = np.where(pred_pos, pos_best_idx, 0)

            tp = int(np.sum((preds > 0) & (preds == arr_labels)))
            fp = int(np.sum((preds > 0) & (preds != arr_labels)))
            fn = int(np.sum((arr_labels > 0) & (preds != arr_labels)))
            p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            micro_f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0

            if eval_pos_classes:
                class_f1s = []
                for c in eval_pos_classes:
                    c_tp = int(np.sum((preds == c) & (arr_labels == c)))
                    c_fp = int(np.sum((preds == c) & (arr_labels != c)))
                    c_fn = int(np.sum((preds != c) & (arr_labels == c)))
                    c_den = 2 * c_tp + c_fp + c_fn
                    class_f1s.append((2 * c_tp / c_den) if c_den > 0 else 0.0)
                macro_f1 = float(sum(class_f1s) / len(class_f1s))
            else:
                macro_f1 = micro_f1

            score = 0.5 * micro_f1 + 0.5 * macro_f1
            if score > best_score or (abs(score - best_score) < 1e-6 and p > best_p):
                best_score = score
                best_head_thr = float(h_thr)
                best_tail_thr = float(t_thr)
                best_micro_f1 = micro_f1
                best_macro_f1 = macro_f1
                best_p = p
                best_r = r

    return {
        "min_rel_prob": round(best_head_thr, 4),
        "min_tail_rel_prob": round(best_tail_thr, 4),
        "tail_class_ids": tail_ids,
        "tail_count_cutoff": int(tail_count_cutoff),
        "eval_pos_f1": round(best_micro_f1, 4),
        "eval_pos_macro_f1": round(best_macro_f1, 4),
        "eval_pos_precision": round(best_p, 4),
        "eval_pos_recall": round(best_r, 4),
    }


def fit_re_rejection_threshold(
    probs: Sequence[Sequence[float]] | np.ndarray,
    labels: Sequence[int] | np.ndarray,
    *,
    no_rel_index: int = 0,
    min_thr: float = 0.15,
    max_thr: float = 0.85,
) -> dict[str, float]:
    """Tìm ngưỡng từ chối NO_RELATION tối ưu Micro-F1 của các lớp dương trên tập eval."""
    arr_probs = np.asarray(probs, dtype=np.float64)
    arr_labels = np.asarray(labels, dtype=np.int64)
    if len(arr_labels) == 0 or arr_probs.ndim != 2 or arr_probs.shape[1] <= 1:
        return {"min_rel_prob": 0.35, "eval_pos_f1": 0.0, "eval_pos_precision": 0.0, "eval_pos_recall": 0.0}

    # Nếu ma trận xác suất có no_rel_index != 0, hoán vị tạm cột no_rel_index về 0
    if no_rel_index != 0:
        cols = [no_rel_index] + [c for c in range(arr_probs.shape[1]) if c != no_rel_index]
        col_map = {old_c: new_c for new_c, old_c in enumerate(cols)}
        arr_probs = arr_probs[:, cols]
        arr_labels = np.array([col_map.get(int(y), 0) for y in arr_labels], dtype=np.int64)

    best_thr = 0.35
    best_f1 = -1.0
    best_p = 0.0
    best_r = 0.0

    p0_vec = arr_probs[:, 0]
    pos_best_idx = np.argmax(arr_probs[:, 1:], axis=-1) + 1
    pos_best_prob = np.max(arr_probs[:, 1:], axis=-1)

    for thr in np.linspace(min_thr, max_thr, 71):
        pred_pos = (pos_best_prob >= float(thr)) & (pos_best_prob > p0_vec)
        preds = np.where(pred_pos, pos_best_idx, 0)

        tp = int(np.sum((preds > 0) & (preds == arr_labels)))
        fp = int(np.sum((preds > 0) & (preds != arr_labels)))
        fn = int(np.sum((arr_labels > 0) & (preds != arr_labels)))
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        if f1 > best_f1 or (abs(f1 - best_f1) < 1e-6 and p > best_p):
            best_f1 = f1
            best_thr = float(thr)
            best_p = p
            best_r = r

    return {
        "min_rel_prob": round(best_thr, 4),
        "eval_pos_f1": round(best_f1, 4),
        "eval_pos_precision": round(best_p, 4),
        "eval_pos_recall": round(best_r, 4),
    }
