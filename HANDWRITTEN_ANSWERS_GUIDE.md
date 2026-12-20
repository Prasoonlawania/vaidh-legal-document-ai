# Vaidh v5 — Guide for the 10 required handwritten answers

**This is a preparation guide, not the required handwritten submission.** Read the code and source artifacts, write your own 2–4 line answers for each of the ten assignment questions, and scan all ten numbered answers into one PDF. Keep the exact question wording from page 12 of `Applied_AI_Assignment.pdf`.

> **Updated for Question 8 (v6):** Both models are now trained and saved: the contextual TF-IDF + Multinomial Softmax baseline (public_eval Macro-F1 **0.7303**) and the fine-tuned pretrained Transformer `prajjwal1/bert-tiny` (10 epochs, `lr=2e-4`, CPU; dev Macro-F1 **0.7564**, public_eval Macro-F1 **0.0062 -> 0.6832**, gain **+0.6770**). Cite the exact model you describe and report the trade-off honestly.

## 1. PDF processing, extracted phrase and preservation check

- Example: `controlled_ocr_en_scan.pdf`, page 1 (`outputs/task1_results.json`, key `controlled-ocr-en`).
- Native extraction found 0 characters, so `extract_pdf_page()` used Tesseract English OCR. The extracted sentence includes: **“The invoice has NOT been fully paid.”** English CER is 0.94% exact and 0.00% whitespace/NFKC-normalized; `NOT`, `INR 480,000` and `INR 80,000` are preserved. The controlled Hindi scan has 1.62% exact CER and 0.65% whitespace/NFKC-normalized CER, with Hindi negation/amount preservation flags true. The Hindi statute page also uses OCR after legacy CMap corruption is detected, but no supplied CER reference exists for that page.
- Code to cite: `vaidh/task1_ingest.py` → `extract_pdf_page()`, `ocr_pdf_page()`, `check_critical_preservation()`.

## 2. Duplicate and corrected-version reference

- Duplicate files: `data/raw_pdfs/statute_contract_source_hi.pdf` and `data/raw_pdfs/statute_contract_source_hi_duplicate.pdf`.
- Their SHA-256 values are identical (`99f550c80981edcd063bc82d2a4fcb434e3257a435ed76bdda7ca1115752b74e`); decision: retain the second as an alias, not a second document. See `outputs/task1_results.json` → `duplicate_check`.
- Historical payment citation `matter-a-response@v1` still resolves to `data/matters/matter-a/response_v1.pdf` (28 March 2026) after v2 (30 March 2026) becomes latest; see `old_link_check` and `outputs/task5_results.json` → `revision_switch`.

## 3. Sparse, Dense and Hybrid retrieval

- For Q01, first document IDs: **Sparse:** `sc-796c056cd27c4167`; **Dense:** `sc-26aa2adfaf277f30`; **Hybrid:** `sc-796c056cd27c4167`.
- Counts: 244 corpus records, 1,000,000 words and 6,960 passages (`outputs/task2_results.json` → `index_coverage`). Sparse and Hybrid share the top document on Q01; Dense's first document differs.
- Code to cite: `vaidh/task2_retrieval.py` → `HybridLegalIndex.search()`; evaluation output: `outputs/task2_results.json` → `per_query[Q01]`.

## 4. Graph path and OFF/ON scores

- Example path: `sc-796c056cd27c4167` → `law::section_74` → `statute-contract-extract`.
- Relationship names: `mentions_section`, then `defined_in_extract`. `outputs/task2_results.json` → `graph_rag.per_query` includes the supporting source excerpts and offsets.
- On the three tested graph questions Q01/Q04/Q09, average OFF and ON metrics are unchanged at 1.000 for document Recall@5, document MRR@5, passage Recall@5 and passage MRR@5. This is a ceiling result on the selected small graph, not a claim that GraphRAG generally improves retrieval.
- Code to cite: `build_small_knowledge_graph()` and `apply_graph_expansion()` in `vaidh/task2_retrieval.py`.

## 5. Hard-negative row and leakage check

- Example: row **2**, question `TQ01`, source `sc-45e5c37cca63743f::p0131`, label `0`, type `hard_negative_cross_family` (`artifacts/task3_checked_pairs.jsonl`). The passage shares terms with the query (BM25 16.23) but discusses temporary restraint under Section 33, not forfeiture/Section 74; the reason field explains why it is a hard negative.
- The builder checks that selected training documents belong to the supplied `train` split, excludes public-evaluation reference documents, checks reference-snippet overlap and asserts that train/validation case-family sets do not overlap.
- Code to cite: `build_and_verify_task3_pairs()` in `vaidh/task3_reranker.py`; audit: `outputs/task3_results.json` → `dataset_audit`.

## 6. Two ablation runs and ranking impact

- The single change is the training objective: Pointwise BCE versus Pairwise RankNet. Both use the same eight features, L2=0.5, same top-20 Hybrid candidate pool and only the 56 train pairs; the 16 validation pairs are held out for model selection.
- Public averages: Hybrid Doc R@5/MRR@5 = **1.000/0.925**, Passage R@5/MRR@5 = **0.600/0.600**. Pairwise RankNet Doc = **1.000/0.850**, Passage = **0.500/0.500**. Pointwise BCE has the same public averages in this run.
- For Q01, the reference document's raw passage rank moves from **#1** under Hybrid to **#7** under either reranker. This is an honest negative result; the learned rerankers are not selected as an improvement over Hybrid.
- Code to cite: `fit_pointwise_bce()`, `fit_pairwise_ranknet()`, `run_task3()`; metrics: `outputs/task3_results.json`.

## 7. Corrected reply and missing petition date

- Fixed 28 March 2026 claim: C03 is `supported` when citing response v1; C04 is `unsupported` when the same 28 March claim is checked against corrected response v2 dated 30 March 2026.
- The petition's receipt date is represented as JSON `null` with status `missing`; it must not be inferred from the respondent's assertion. The payment comparison labels party statements as assertions, not court findings.
- Code to cite: `compare_client_a_accounts()` and `run_claim_checks()` in `vaidh/task4_evidence.py`; output: `outputs/task4_results.json` → `comparison_v1`, `comparison_v2`, `claim_checks`.

## 8. Semantic-role classifier, changed role and fine-tuned pretrained model

- The measured offline model uses previous/current/next span TF-IDF context plus discourse cues and a 12-class Multinomial Softmax head. On the 337 public-evaluation spans, Macro-F1 changes from **0.0828** for the untrained head to **0.7303** after fitting; accuracy is **0.6944**. FACT (0.302 F1) and DOCUMENT_STATUS (0.320 F1) remain weak.
- Example: Client A meeting span `M04/S014`, Nisha: “Decision: we will use the corrected reply as the current response for our working comparison and retain the original for tracing older citations.” Prediction changes from `LEGAL_REFERENCE` (initial) to `DECISION` (trained). See `outputs/meeting_public_eval_predictions.jsonl`.
- Minutes preserve missing owners/deadlines as `not stated`, keep recommendations separate, and mark some actions as potentially revised/cancelled. **Pretrained Transformer result (`prajjwal1/bert-tiny`, 10 epochs, `lr=2e-4`, CPU, 308.95s):** public_eval Macro-F1 rose from **0.0062** (untrained head) to **0.6832** (accuracy **0.6795**, gain **+0.6770**; dev Macro-F1 **0.7564**). On `matter-a-meeting/S014` (Nisha), prediction changed from `DOCUMENT_STATUS` to `DECISION`. Strongest: `DEADLINE` (0.9565), `SCHEDULED_EVENT` (0.9091), `RISK` (0.8667); weakest: `DOCUMENT_STATUS` (0.2581), `FACT` (0.2712). See `outputs/pretrained_meeting_eval.json` and `models/pretrained_meeting_encoder/`.

## 9. Client A revision and Client B isolation

- Current Client A reply version is v2 dated **30 March 2026**; old citation `matter-a-response@v1` still opens the 28 March 2026 file and is marked superseded.
- Under Client B, invoice `INV-2026-017` is scoped to Malabar Trading / Coastal Devices: its private note says INR 160,000 was paid on 7 April 2026 and INR 320,000 remains unpaid; `A-CEDAR-741` is absent and Client A minutes access is denied.
- Code to cite: `_scope_task1()` through `_scope_task5()` in `app.py`, `ClientIsolatedWorkspace` in `vaidh/task5_dependability.py`, and `tests/test_privacy_isolation.py`.

## 10. Optimization, measurement and quality check

- Latest packaged run: brute-force BM25 mean **632.10 ms** versus inverted-index BM25 mean **35.33 ms** across **10 query checks** (17.89×, 94.4% lower mean latency). Top-1 output agreement is **10/10**. Hybrid cold full-corpus query mean was **9.22 ms**; invoice cache cold/warm was **69.08 ms / 0.0008 ms**; process peak RSS was **306.12 MiB** in this environment.
- This is an apples-to-apples BM25 formula comparison (not a comparison of two different retrieval algorithms). Retain the indexed version because the ranking top-1 agrees on all ten checks while mean latency is lower. Timings are machine-dependent.
- Code to cite: `benchmark_search_optimization()` in `vaidh/task5_dependability.py`; output: `outputs/task5_results.json` → `performance_benchmark`.

---

**Before handwriting:** independently open every cited artifact, check the source text, and make sure you can explain each code function. These are answer notes, not a substitute for understanding the implementation. The applicant must write the final answers by hand and scan them; this Markdown file is not the submission PDF.
