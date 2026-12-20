# Vaidh v6 - Final audit notes (with fine-tuned Transformer)

## Changes made in this audited package

1. Re-ran the full five-task pipeline against the supplied assignment pack and synchronized all packaged `outputs/`, reranker checkpoints, predictions and report values to that run (31.66 seconds in the measured environment).
2. Reprocessed the controlled Hindi scan and the corrupted Hindi statute page using the available Tesseract `hin` data. The controlled Hindi scan reports 1.62% exact CER and 0.65% whitespace/NFKC CER; negation and amount checks pass. No CER is claimed for the statute page because the pack does not supply a matching reference text.
3. Replaced stale README and handwritten-answer guide OCR/performance values with the current run values.
4. Built a public-only offline `Vaidh_Demo_Dashboard.html` from the live frontend and matter-scoped outputs. It embeds no private client records, makes its offline status explicit, and can inspect the 72 public Task 3 rows without a server. PDF opening and private-matter operations are explicitly live-server-only.
5. Added/retained live source-PDF opening through a backend allowlist, optional GraphRAG on live search, clickable answer citations and path evidence, Task 3 pair inspection and optimizer logs, all 11 meeting-minute sections with transcript span links, and runtime checkpoint status.
6. Repaired the optional pretrained meeting fine-tuning script to read the supplied JSONL split manifests, validate transcript offsets and meeting-level disjointness, select using dev Macro-F1, and run public evaluation only after selection.
7. Added HTTP-level privacy/security tests for the five task endpoints, Q10 filtering, claim/minute/sample-error isolation, invoice/comparison defaults, source-PDF authorization, GraphRAG, pair artifacts, core checkpoints and the offline dashboard.
8. Generated this two-page technical report and included an identical copy inside the ZIP.

## Verification performed

- `python scripts/run_all.py`: completed; outputs and checkpoints regenerated.
- `python tests/test_privacy_isolation.py`: passed.
- `python -m py_compile app.py scripts/*.py vaidh/*.py tests/*.py`: passed.
- JavaScript syntax check for `static/index.html` and `Vaidh_Demo_Dashboard.html`: passed.
- Pretrained script split loader: tested against 80 train meetings / 3,893 spans, 10 dev meetings / 316 spans, and 10 public-evaluation meetings / 337 spans.
- `REPORT.pdf`: rendered and visually checked; exactly two pages.
- ZIP: archive integrity check performed after packaging.

## Still required before the lab submission

1. **Pretrained Transformer (DONE in v6):** Fine-tuned `prajjwal1/bert-tiny` (10 epochs, `lr=2e-4`, `batch_size=16`, `max_length=160`, `seed=42`, CPU, `308.95s`) using `scripts/train_pretrained_meeting.py` (`torch 2.16.0+cpu`, `transformers 4.57.6`, `safetensors 0.8.0`). Best dev Macro-F1: **0.7564** (epoch 10). Public eval (337 spans, 10 unseen meetings): **0.0062 -> 0.6832** Macro-F1 (**+0.6770**), accuracy **0.6795**. Checkpoint saved to `models/pretrained_meeting_encoder/`; logs/predictions saved to `outputs/pretrained_meeting_*`.
2. **Manual label review:** Read and verify the relevance of all 72 Task 3 question-passage labels. Automated offset/split/passage-type checks do not replace human review.
3. **Handwritten answers:** Write the ten answers yourself (2-4 lines each) and scan them into one PDF. The Markdown guide is not the handwritten deliverable.
4. **Demo recording:** Record a 3-4 minute video against the live FastAPI application, not the offline dashboard. Show actual interactions and be prepared to explain the known model limitations.
5. **Final human review:** Run the package on your own computer with the lab data pack, check the generated outputs and links, and confirm all deliverables open before submission.

This package does not claim 100% assignment completion. It is a reproducible, independently checked offline build with the outstanding requirements explicitly identified.
