# HistoryDistill — Reproducibility Package

Official companion reproducibility repository for the research *** :

> **A Hybrid Database and LLM Verification Framework for Modeling Vietnamese Historical Knowledge via the 5W1H Methodology**
> Viet-Hoang Tran<sup>1,\*</sup> ([ORCID: 0009-0008-2796-7787](https://orcid.org/0009-0008-2796-7787)), Trung-Hieu Bui<sup>1</sup>
> <sup>1</sup> FPT School of Business & Technology (FSB), FPT University, Hanoi, Vietnam
> <sup>\*</sup> Corresponding author: `viethoangtran171@gmail.com`
> Repository: https://github.com/quac17/HistoryDistill-Reproducibility

---

## 1. Overview

**HistoryDistill** is a hybrid database (**PostgreSQL 16** Master Registry + **Neo4j 5** Verified-Only Graph) and small-to-large verification framework for transforming Vietnamese historical texts into a provenance-grounded **5W1H Knowledge Graph** (closed schema of **8 entity types** and **28 directed relation types**, enforcing 100% verbatim `text[start:end] == quote` alignment).

Key verified highlights reproduced by the artifacts in this repository:
- **G5 Historical Name Resolution (`413` hard pairs):** **97.12% F1**, **1.46% false-merge rate**, **98.0%** operational audit accuracy (`49/50`).
- **PhoBERT 2×2 Cross-Evaluation (`test_v1` vs. `test_v2`):** Evaluating the exact same `V10-AL (seed=2026)` weights on audited **Goldset v2** lifts strict NER by **+10.52 pp** (`55.00% → 65.52%`) and cuts E2E hallucination by **−13.39 pp**, confirming the *Re-DocRED* label-incompleteness effect.
- **50-Passage Three-Way Benchmark (`Goldset v2`, 0% train leakage):** Flow 1 (`F1_ver3`, Verify-Only DB-Verify) achieves **100% schema conformance**, **70.48% strict / 73.69% relaxed NER F1** (`p < 0.001` vs. standalone PhoBERT; `p = 0.008` vs. post-guarded Gemini 3 Flash), cuts output/reasoning tokens by **71.4%**, and achieves **95% verbatim audit fidelity** with **0** fabrications.
- **Full-598 Scaling (`F1_ver3` vs. `F1_ver4` Selective Bounded-ADD):** Both sustain **100% schema conformance (`598/598`)** with `0` API errors. Enabling Selective Bounded-ADD on only **15.22%** (`91/598`) hardest passages lifts `test_v2` to **69.64% strict / 72.03% relaxed NER F1** and **22.14% E2E RE** (nearly doubling E2E RE from `13.79% → 26.51%` on the 11 triggered passages) for only **+4.3%** extra total tokens while quarantining `230/589` (`39.05%`) invalid LLM addition proposals.
- **Zero-LLM Hybrid Retrieval (`F2_ver3`, 46 queries / 598 passages):** **100% EL Acc**, **100% trap safety**, **98.33% Recall@5**, **100% MRR@5**, **98.10% nDCG@5**, and **96.55% mode alignment** at **12.31 ms** median latency.

---

## 2. Repository Structure

```text
HistoryDistill-Reproducibility/
├── schema/                 # Closed 8-entity / 28-relation catalog, strict Pydantic models, ROC weights
├── prompts/                # Exact system prompts for F1_ver3 (Verify-Only) & F1_ver4 (Selective Bounded-ADD)
├── sql/ & cypher/          # PostgreSQL 16 Master Registry DDL + search indexes & Neo4j 5 constraints
├── pipeline/               # Historical preprocessing (chunking, footnotes, normalize, pronouns, hard_flags,
│                           # routing, query_parser) + PhoBERT dual-layer training & calibration scripts
├── services/               # Flow 1 ingestion, G5 resolver, OpenAI-compatible ArbiterClient, Flow 2 retrieval, tests
├── api/                    # FastAPI REST endpoints & DTOs
├── docker/                 # Docker Compose stack (PostgreSQL + Neo4j + Flow 1 API) & sanitized .env.example
├── data/                   # Public reference catalogs (103 eras, 111 deixis, ROC credibility) & eval JSONs
├── notebooks/              # Sanitized Colab GPU notebooks (V11 3-seed, Full-598 F1_ver3, Full-598 F1_ver4)
├── figures/                # High-resolution (300 DPI) English architecture and benchmark figures
├── scripts/
│   └── verify_paper_numbers.py   # One-command verification of all metrics reported in Tables 1–5
└── SUPPLEMENTARY_REPRODUCIBILITY.md
```

---

## 3. Quick Verification (No API Key or GPU Required)

```bash
# 1. Install minimal dependencies
pip install -r requirements.txt

# 2. Verify all headline metrics reported in VJCS Tables 1–5 from packaged evaluation JSON artifacts
python scripts/verify_paper_numbers.py

# 3. Run automated offline unit tests (preprocessing, routing, G5 vetoes, F1_ver4 quarantine, Flow 2 retrieval)
pytest -q pipeline/ services/test_flow1_bounded_add.py services/test_flow2_retrieval.py
```

---

## 4. Open `ArbiterClient` Architecture & Local LLM Support (Qwen / Ollama)

All Branch 2 LLM verification calls are encapsulated in `services/arbiter_client.py` behind a vendor-agnostic **OpenAI-compatible (`/v1/chat/completions`)** adapter (`ProviderEndpoint`).

- **Experimental setup reported in the paper:** `Gemini 3 Flash` via Vertex AI Application Default Credentials (`ARBITER_PROVIDER=vertex_adc`) due to workstation GPU VRAM constraints.
- **Zero-code-change transition to 100%-offline Local LLM (`Qwen / Ollama`):** When deploying on a workstation/server with a 16–24 GB VRAM GPU, pull a quantized Qwen model in Ollama (e.g., `ollama pull qwen2.5:14b-instruct` or `ollama pull qwen3:14b`) and configure `.env` using `docker/.env.example`:
  ```env
  ARBITER_PROVIDER=openai_compat
  GEMINI_BASE_URL=http://localhost:11434/v1
  GEMINI_API_KEY=ollama
  GEMINI_MODEL=qwen2.5:14b-instruct
  ```
  No changes to routing thresholds, prompts, or `Schema-Safe Fix Quarantine` are required.

---

## 5. Data & Ethical Note

- All public reference catalogs (`init_reference.json`, `init_deixis.json`, `init_source_credibility.json`), evaluation summaries, and the 46-query Flow 2 benchmark (`queries_f2_full598.jsonl`) are included directly in `data/`.
- No API keys, OAuth credentials, `.env` files, or bulky model weight binaries (`.pt`/`.bin`) are committed to this repository. Full fine-tuned PhoBERT checkpoints and full-text standoff corpora from published Vietnamese historical translations are shared strictly for academic verification upon reasonable request to the corresponding author.

---

## 6. Citation

```bibtex
@article{tran2026historydistill,
  title   = {A Hybrid Database and LLM Verification Framework for Modeling Vietnamese Historical Knowledge via the 5W1H Methodology},
  author  = {Tran, Viet-Hoang and Bui, Trung-Hieu},
  journal = {Vietnam Journal of Computer Science},
  year    = {2026},
  note    = {Submitted manuscript}
}
```

## 7. License

Source code is released under the **MIT License** (see `LICENSE`). Evaluation summaries and supplementary documentation are shared under **CC BY 4.0**.
