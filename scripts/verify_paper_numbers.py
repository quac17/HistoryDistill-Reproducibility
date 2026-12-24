# -*- coding: utf-8 -*-
"""One-command verification of all headline metrics reported in VJCS Tables 1-5."""
from __future__ import annotations

import json
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parents[1] / "data" / "eval"


def _load(name: str) -> dict:
    return json.loads((EVAL_DIR / name).read_text(encoding="utf-8"))


def main() -> int:
    # Table 1: G5 Historical Name Resolution (413 hard pairs)
    g5_data = _load("g4_vs_g5_colab_results.json")
    g5 = g5_data["test_comparison"]["G5_phobert_hard_mining_ditto_veto"]
    f1_g5 = g5["f1"] * 100 if g5["f1"] <= 1.0 else g5["f1"]
    fmr_g5 = g5.get("false_merge_rate", g5.get("fm_rate", 0.0))
    fmr_g5 = fmr_g5 * 100 if fmr_g5 <= 1.0 else fmr_g5
    assert abs(f1_g5 - 97.12) < 0.05, f"G5 F1 mismatch: {f1_g5}"
    assert abs(fmr_g5 - 1.46) < 0.05, f"G5 FMR mismatch: {fmr_g5}"
    print(f"[PASS Table 1] G5 413-pair F1 = {f1_g5:.2f}% | False-Merge Rate = {fmr_g5:.2f}%")

    # Table 2: Standalone PhoBERT V10-AL / V11 2x2 matrix
    v11 = _load("phobert_v11_3seed_summary.json")
    v11_agg = v11["test_v2_aggregate"]
    ner_s_v11 = v11_agg["ner_strict_f1"]["mean"]
    ner_r_v11 = v11_agg["ner_relaxed_f1"]["mean"]
    ner_s_v11 = ner_s_v11 * 100 if ner_s_v11 <= 1.0 else ner_s_v11
    ner_r_v11 = ner_r_v11 * 100 if ner_r_v11 <= 1.0 else ner_r_v11
    assert abs(ner_s_v11 - 65.13) < 0.15, f"V11 strict NER mismatch: {ner_s_v11}"
    assert abs(ner_r_v11 - 69.02) < 0.15, f"V11 relaxed NER mismatch: {ner_r_v11}"
    print(f"[PASS Table 2] V11 3-seed test_v2 NER Strict = {ner_s_v11:.2f}% | Relaxed = {ner_r_v11:.2f}%")

    # Table 3: 50-passage three-way benchmark (Goldset v2, 0% leakage)
    b50 = _load("et_paper_50chunks_3way_goldv2_benchmark.json")
    assert b50["pilot_chunks"] == 50
    arm1 = b50["arm1_pure_phobert_075"].get("eval", b50["arm1_pure_phobert_075"])
    arm2 = b50["arm2_gemini3_post_guard"].get("eval", b50["arm2_gemini3_post_guard"])
    arm3 = b50["arm3_flow1_f1_ver3_cold_start"].get("eval", b50["arm3_flow1_f1_ver3_cold_start"])
    tok_red = b50["arm3_flow1_f1_ver3_cold_start"]["token_reduction_vs_arm2_pct"]
    pct = lambda v: v * 100 if v <= 1.0 else v
    a3_s, a3_r = pct(arm3["ner_strict_f1"]), pct(arm3["ner_relaxed_f1"])
    assert abs(a3_s - 70.48) < 0.05, f"50-chunk F1_ver3 strict NER mismatch: {a3_s}"
    assert abs(a3_r - 73.69) < 0.05, f"50-chunk F1_ver3 relaxed NER mismatch: {a3_r}"
    assert abs(tok_red - 71.4) < 0.1, f"Token reduction mismatch: {tok_red}"
    print(
        f"[PASS Table 3] 50-passage Goldset v2 | F1_ver3 NER = {a3_s:.2f}% / {a3_r:.2f}% "
        f"| Token reduction = {tok_red:.1f}% "
        f"| PurePhoBERT = {pct(arm1['ner_strict_f1']):.2f}% | Gemini3 = {pct(arm2['ner_strict_f1']):.2f}%"
    )

    # Table 4: Full-598 F1_ver3 vs F1_ver4 (Selective Bounded-ADD)
    f3_eval = _load("flow1_full_F1_ver3_goldv2_eval.json")
    assert f3_eval["true_schema_ok_chunks"] == "598/598" and f3_eval["true_schema_conformance_rate"] == 1.0
    t60_v3 = f3_eval["subsets"]["test_v2_60"]
    v3_s = t60_v3["ner_strict_f1"] * 100
    v3_r = t60_v3["ner_relaxed_f1"] * 100
    assert abs(v3_s - 68.85) < 0.05, f"Full-598 F1_ver3 test_v2 strict mismatch: {v3_s}"

    f4 = _load("flow1_full_F1_ver4_summary.json")
    assert f4["schema_pass"] == 598
    t60_v4 = f4["metrics_goldv2"]["test_v2_60"]
    assert abs(t60_v4["ner_strict_f1"] - 69.64) < 0.05
    assert abs(t60_v4["e2e_re_micro_f1"] - 22.14) < 0.05
    print(
        f"[PASS Table 4] Full-598 Schema 598/598 (100%) | test_v2 F1_ver3 = {v3_s:.2f}%/{v3_r:.2f}% "
        f"| F1_ver4 = {t60_v4['ner_strict_f1']:.2f}%/{t60_v4['ner_relaxed_f1']:.2f}% (E2E RE {t60_v4['e2e_re_micro_f1']:.2f}%)"
    )

    # Table 5: Flow 2 (F2_ver3, zero-LLM) on 46 queries over 598 passages
    f2 = _load("F2_ver3_full598_46queries_summary.json")
    hyb = f2["strategies"]["hybrid"]["metrics"]
    rec5 = hyb["recall_at_5"] * 100
    ndcg5 = hyb["ndcg_at_5"] * 100
    safe = hyb["safety_acc"] * 100
    p50 = hyb["latency_p50_ms"]
    assert abs(rec5 - 98.33) < 0.05, f"F2_ver3 Recall@5 mismatch: {rec5}"
    assert abs(ndcg5 - 98.10) < 0.05, f"F2_ver3 nDCG@5 mismatch: {ndcg5}"
    assert abs(safe - 100.0) < 0.05, f"F2_ver3 Safety mismatch: {safe}"
    print(f"[PASS Table 5] Flow 2 F2_ver3 Hybrid (0-LLM) | Recall@5 = {rec5:.2f}% | nDCG@5 = {ndcg5:.2f}% | Safety = {safe:.1f}% | p50 = {p50:.2f} ms")
    print("\nALL VJCS PAPER METRICS VERIFIED SUCCESSFULLY.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
