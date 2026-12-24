# Supplementary Material & Reproducibility Appendix

Companion technical appendix for **"A Hybrid Database and LLM Verification Framework for Modeling Vietnamese Historical Knowledge via the 5W1H Methodology"** (*Vietnam Journal of Computer Science*).

## S1. Closed 5W1H Schema (8 Entity Types and 28 Directed Relations)

| Semantic Group | Valid Relations & `(Head -> Tail)` Type Pairs | Mandatory Attributes |
| :--- | :--- | :--- |
| **Event Participation (Who/What)** | `COMMANDED` (Person -> Event), `PARTICIPATED_IN` (Person/Group -> Event), `OPPOSED_IN` (Person/Group -> Event) | None |
| **Space & Time (Where/When)** | `TOOK_PLACE_AT` (Event -> Place), `OCCURRED_DURING` (Event -> TimeSpan), `LOCATED_IN` (Place -> Place), `CAPITAL_OF` (Place -> Group), `RESIDED_AT` (Person/Group -> Place) | `RESIDED_AT`: `place_role in {BIRTHPLACE, HOMETOWN, RESIDENCE, DEATHPLACE, EXILE}` |
| **Politics & Organization** | `RULED` (Person -> Group), `SERVED_IN` (Person -> Group), `MEMBER_OF` (Person -> Group), `FOUNDED` (Person/Group -> Group/Place), `GOVERNED` (Person/Group -> Place), `SUCCEEDED` (Person/Group -> Person/Group) | None |
| **Social & Conflict** | `FAMILY_RELATION` (Person -> Person), `TEACHER_OF` (Person -> Person), `ALLIED_WITH`, `RIVAL_OF`, `REBELLED_AGAINST`, `SUPPORTS` (Person/Group -> Person/Group) | `FAMILY_RELATION`: `role in {PARENT, CHILD, SIBLING, SPOUSE, KIN}` |
| **Causality & Strategy (Why/How)** | `CAUSED`, `PRECEDED`, `SUB_EVENT_OF` (Event -> Event), `EMPLOYED_STRATEGY` (Person/Group -> Concept) | None |
| **Heritage & Culture** | `AUTHORED` (Person/Group -> Artifact/Source), `COMMEMORATED` (Artifact/Place -> Person/Event), `LEFT_HERITAGE` (Person/Group -> Artifact/Place), `INFLUENCED_BY` (Person/Group/Event/Artifact -> Concept/Person/Source) | None |

## S2. Four Historical Domain Veto Rules (G5 Resolver)

| Veto Rule | Blocked Confusable Example | Deterministic Check |
| :--- | :--- | :--- |
| **1. Place Type-Modifier** | "Văn miếu Bắc Ninh" != "Văn miếu Quốc Tử Giám" | Shared toponym prefix (*văn miếu, chùa, đền, thành, sông...*) requires modifier Jaro–Winkler >= 0.75. |
| **2. Dynastic Qualifier & Core-Name** | "Nhà Tiền Lý" != "Nhà Lý" and != "Nhà Tiền Lê" | Both dynastic qualifier (*tiền, hậu, sơ, trung, bắc, nam*) and stripped surname core (`ly != le`) must match. |
| **3. Ordinal / Year** | "Kháng chiến lần 1" != "lần 2"; "1258" != "1285" | Rejects merges whenever differing campaign ordinals or solar years appear. |
| **4. Title Subset** | "Đại Việt sử ký" != "Đại Việt sử ký toàn thư" | For `Source`/`Artifact`, blocks merges when word lengths differ and token Jaccard < 0.78. |

## S3. PhoBERT V10-AL, Flow 1 (`F1_ver3` / `F1_ver4`), and Open `ArbiterClient` Hyperparameters

| Component | Configuration |
| :--- | :--- |
| **Preprocessing (`pipeline/`)** | Standoff chunking `MIN=80, TARGET=160, MAX=200` words; 5 footnote classes; `103` reign eras, `60` Can–Chi cycles, `8` classical units; `111` deixis entries (`SALIENCE_WINDOW=3`, `TITLE_ATTACHED_GUARD`) |
| **Backbone (`phobert_extractor.py`)** | `vinai/phobert-base-v2` (loaded 100% offline from local `config.json` + fine-tuned weights) |
| **Nested NER Architecture** | Two parallel BIO + Viterbi CRF layers: Layer A (`Event`, `Artifact`); Layer B (`Person`, `Group`, `Place`, `TimeSpan`, `Concept`, `Source`); `freeze_layers_ner = 0`, `lr_ner = 4e-5`, `15` epochs |
| **RE Head & Calibration** | Entity-typed markers `[H:<Type>]...[T:<Type>]`, `freeze_layers_re = 6`, `lr_re = 2e-5`, Focal Loss (`gamma = 2.0`), Temperature Scaling (`ECE_RE = 0.0091–0.0161`), inference threshold `0.75` (`0.7286` tail floor for `support < 30`), `max_located_in_char_dist = 220` |
| **Seeds & Splits** | Fixed seeds `42, 123, 2026`; locked split `train_v2 = 478`, `eval_v2 = 60`, `test_v2 = 60` (0% leakage) |
| **Three-Branch Gate (`routing.py`)** | Entity Fast-Path `>= 0.75` (KB) / `>= 0.85` (new); Relation Fast-Path `>= 0.82` (KB) / `>= 0.88` (new); `ITEM_HITL_MAX = 0.45` (`0.50` legacy chunk level); Layer-0 drops HITL-endpoint relations (`275` edges dropped at 0 tokens); Anti-Leak gate blocks `Event <= 2` words & generic nouns |
| **LLM Arbiter (`arbiter_client.py`)** | Experimental runs: `google/gemini-3-flash-preview` via Vertex AI ADC (`temperature = 0`, `reasoning_effort = "low"`, 5 parallel workers, Rolling KB synced every 20 passages). OpenAI-compatible adapter (`openai_compat`) supports zero-code-change migration to local **Qwen / Ollama** (`http://localhost:11434/v1`). |
| **`F1_ver4` Selective Bounded-ADD** | Triggered on `91/598` (`15.22%`) passages (`hitl_ratio >= 0.20 & hitl >= 2`, or `< 4.5 E/500 chars` for `>= 200` chars, or `<= 4 E` for `>= 150` chars); hard cap `<= 6E, <= 6R`; deterministic quarantine rejected `230/589` (`39.05%`) proposals while preserving `598/598` (100%) schema conformance |

## S4. Corpus Composition (598 Passages across 12 Sources) & 46 Flow 2 Queries

- **12 Historical & Educational Sources (598 clean passages):** *Đại Việt sử ký toàn thư* (139), *Đại Việt thông sử* (107), *Grade 7 History & Geography Textbook* (93), *Khâm định Việt sử thông giám cương mục* (71), *Grade 8 History & Geography Textbook* (43), *An Nam chí lược* (35), *Lam Sơn thực lục* (35), *Việt Nam sử lược* (30), *Đại Việt sử lược* (25), *Việt điện u linh tập* (8), *Lĩnh Nam chích quái* (8), *GDPT 2018 Exam Reference* (4).
- **46 Flow 2 Evaluation Queries (`data/eval/queries_f2_full598.jsonl`):** G1 Standard & Mode Switching (10), G2 Imperial Taboo / Alias / Unaccented (10), G3 Homonyms & Temporal Disambiguation (8), G4 Natural & Multi-Entity Questions (9), G5 G5 Veto Traps, Typos & Folk-vs-Chronicle Corroboration (9).
