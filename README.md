# Vaidh - Applied AI Legal Document Intelligence (v6 — with fine-tuned Transformer)

**Exploration Lab, IIT Kanpur - Applied AI Developer Assignment**  
A local CPU-first application for PDF/OCR ingestion, source-preserving document versions, full-corpus retrieval, GraphRAG, passage reranking, claim verification, contextual meeting-role classification, structured minutes, performance measurement and matter-scoped access controls.

> **Completion status - read before submission.** This v6 package includes **both** the contextual TF-IDF + Multinomial Softmax baseline (public_eval Macro-F1 **0.7303**, accuracy **0.6944**) **and** a fine-tuned compact pretrained Transformer (`prajjwal1/bert-tiny`, 10 epochs, `lr=2e-4`, CPU; dev Macro-F1 **0.7564**, public_eval Macro-F1 **0.6832**, accuracy **0.6795**, **+0.6770** gain over the untrained head at `0.0062`). Saved checkpoint: `models/pretrained_meeting_encoder/`. Still required before submission: manually verify all 72 Task 3 question-passage labels, write and scan the ten handwritten answers into one PDF, and record the final 3–4 minute live demo.

## 1. Quick start

### Prerequisites

- Python 3.10 or newer.
- Tesseract OCR. Install `eng` trained data for English; install `hin` for Hindi OCR.
- The original `Applied_AI_Student_Pack` from the lab. The source dataset is deliberately not duplicated in this ZIP.

### Install, reproduce, test and launch

```bash
python -m venv .venv
source .venv/bin/activate             # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt

# Point to the extracted directory containing data/clean_corpus, data/meetings, etc.
export VAIDH_DATA_ROOT=/path/to/Applied_AI_Student_Pack
# Windows PowerShell:
# $env:VAIDH_DATA_ROOT = 'C:\path\to\Applied_AI_Student_Pack'

python scripts/run_all.py
python tests/test_privacy_isolation.py
uvicorn app:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`. The first live search builds the in-memory BM25/LSA index. Use the **live FastAPI application** for the Client A/Client B workflows and source-PDF opening. The bundled `Vaidh_Demo_Dashboard.html` is a public-only offline preview; it deliberately cannot open source PDFs or access private client data.

## 2. Main application routes and security

- `GET /api/task/{1..5}?matter_id=public|matter-a|matter-b`: returns public content plus only the selected matter's private records. Default scope is `public`.
- `GET /api/source?source_file=...&matter_id=...`: returns a PDF only when its exact relative path is in the public source registry or the selected matter's registry. Path traversal and cross-matter source requests are rejected.
- `GET /api/search?q=...&method=sparse|dense|hybrid&use_graph=true|false`: live full-corpus retrieval; optional public GraphRAG expansion is integrated into the answer path. Filters: `court`, `decision_date_to`, `document_type`.
- `GET /api/task3/pairs?question_id=...`: returns the auditable public training/validation pair artifact. It does not assert that automated checks are a substitute for human label review.
- `GET /api/compare?matter_id=matter-a&version=v1|v2`: dynamic Client A payment comparison; requests outside `matter-a` receive HTTP 403.
- `GET /api/invoice?matter_id=matter-a|matter-b&version=v1|v2`: private invoice workspace; default `public` scope receives HTTP 403.
- `GET /api/model-status`: checks the two reranker checkpoints and offline meeting-classifier checkpoint. Also reports the saved `models/pretrained_meeting_encoder/` checkpoint status.
- `GET /api/simulate/corrupt-pdf` and `GET /api/simulate/missing-model`: exercise actual error paths.

Run `python tests/test_privacy_isolation.py` after changing access-control code. The HTTP-level test suite checks all five task endpoints, Q10 filtering, A/B records, claims/minutes, invoice and comparison access, source-PDF authorization, GraphRAG search, the 72-row pair artifact, core checkpoints and public-only dashboard data. This remains a local assignment prototype without user authentication; matter selection is an evaluation control, not a production identity system.

## 3. Evaluation snapshot from the packaged run

The packaged run used **244 legal records / 1,000,000 words / 6,960 passages** and **100 meeting transcripts / 4,546 labelled spans**. The recorded pipeline wall time was **31.66 seconds** on the build environment described in `REPORT.pdf`; timings vary by hardware and load.

- **Task 1 - OCR and NER:** the Hindi duplicate pair has identical SHA-256 and is retained as an alias. English controlled-scan OCR achieved 0.94% exact CER and 0.00% whitespace/NFKC CER; negation and amounts were preserved. Hindi controlled-scan OCR achieved 1.62% exact CER and 0.65% whitespace/NFKC CER; Hindi negation and amounts were preserved. The legacy Devanagari CMap corruption in the statute page was detected and Hindi OCR fallback was used. No supplied CER reference exists for that statute page, so no CER is claimed for it. Rule-based NER F1 is 1.00 on the supplied Client A petition and response-v1 gold sets (11/11 and 9/9 entities).
- **Task 2 - retrieval:** Sparse BM25 document Recall@5/MRR@5 = 0.900/0.900; Dense LSA-128 = 0.950/0.775; Hybrid RRF = 1.000/0.925. Hybrid passage Recall@5/MRR@5 = 0.600/0.600. GraphRAG was evaluated on Q01/Q04/Q09; OFF and ON both reached 1.000 for the selected graph subset. This is a ceiling result, not evidence of general GraphRAG improvement.
- **Task 3 - reranker:** 72 pairs; 56 train pairs across six families and 16 validation pairs across two held-out families; zero family overlap, zero public-evaluation-document leakage and zero reference-substring leakage. Automated passage-type checks classify all 18 positive candidates as body passages. Human read-through of every label remains the applicant's responsibility. On public evaluation, Hybrid Doc R@5/MRR@5 = 1.000/0.925; BCE and RankNet each = 1.000/0.850. Both rerankers reduce MRR on the public evaluation set and are reported honestly as negative results.
- **Task 4 - claims and meetings:** claim checks C01-C09 = 9/9 correct on supplied examples; false-acceptance rate = 0/6. Offline TF-IDF/softmax baseline: Macro-F1 0.0828 (initial) -> 0.7303 (trained), accuracy 0.6944. Fine-tuned pretrained Transformer (`prajjwal1/bert-tiny`, 10 epochs, `lr=2e-4`): Macro-F1 0.0062 (initial head) -> **0.6832** (trained; dev Macro-F1 0.7564), accuracy 0.6795 (+0.6770 gain). FACT and DOCUMENT_STATUS remain the weakest classes for both models.
- **Task 5 - performance and isolation:** same-formula BM25 comparison over ten queries: brute-force mean = 632.10 ms; indexed mean = 35.33 ms (17.89x faster; 94.4% lower mean latency); top-1 agreement = 10/10. Hybrid RRF cold mean = 9.22 ms. Invoice query cache cold/warm = 69.08 ms / 0.0008 ms. Process peak RSS = 306.12 MiB. These are machine-specific measurements.

## 4. Task 3 checked labels and training logs

- `artifacts/task3_checked_pairs.jsonl` contains 72 question-passage rows: question/family IDs, split role, source document/passage IDs, offsets, passage text, label and rationale.
- `outputs/task3_results.json` records train/validation audits, validation selection, public-evaluation results, learned weights and optimizer logs.
- The live Task 3 UI exposes checked examples, training logs and the public metrics. The public-only offline dashboard embeds only the public pair artifact.
- **Before submission, the applicant must read all 72 source passages and confirm each label/rationale.** The package's automated source-offset, split-leakage and passage-type checks do not constitute a human annotation audit.

## 5. Pretrained meeting model - completed (prajjwal1/bert-tiny)

The measured meeting model is a local TF-IDF + Multinomial Softmax baseline trained from scratch. The assignment's pretrained-encoder/adapter fine-tuning requirement is not yet met. The corrected script reads the supplied `train.jsonl`, `dev.jsonl` and `public_eval.jsonl` manifests; validates transcript source offsets; constructs previous/current/next-span context; checks meeting-level split disjointness; chooses the epoch using dev Macro-F1; and evaluates public_eval only after selection.

When internet access or a compatible local Hugging Face checkpoint is available:

```bash
pip install -r requirements-pretrained.txt
python scripts/train_pretrained_meeting.py --model prajjwal1/bert-tiny --epochs 6 --batch-size 16
```

**Executed result (final saved checkpoint):** `python3 scripts/train_pretrained_meeting.py --model prajjwal1/bert-tiny --epochs 10 --lr 2e-4 --batch-size 16 --max-len 160 --seed 42` completed in **308.95 seconds** on CPU (`torch 2.16.0+cpu`, `transformers 4.57.6`, `safetensors 0.8.0`). Best dev epoch = **10** (dev Macro-F1 **0.7564**, dev accuracy **0.7532**). On `public_eval` (337 spans, 10 unseen meetings, never used for selection), Macro-F1 improved from **0.0062** (untrained head) to **0.6832** (accuracy **0.6795**, gain **+0.6770**). Strongest classes: `DEADLINE` (0.9565), `SCHEDULED_EVENT` (0.9091), `RISK` (0.8667), `ACTION_ITEM` (0.8167), `RECOMMENDATION` (0.8043). Weakest classes: `DOCUMENT_STATUS` (0.2581), `FACT` (0.2712). Saved artifacts: `models/pretrained_meeting_encoder/` (`model.safetensors`, config, tokenizer, metadata), `outputs/pretrained_meeting_eval.json`, `outputs/pretrained_meeting_training_log.jsonl`, and `outputs/pretrained_meeting_predictions.jsonl`. (An earlier 6-epoch run at `lr=3e-5` underconverged at 0.4778 dev / 0.4342 public Macro-F1.)

## 6. Environment and known limitations

Measured build environment: Linux x86_64; Python 3.13.5; 3 vCPUs; approximately 5.8 GiB available memory; Tesseract 5.5.0 with `eng` and `hin`; NumPy 2.3.5; pandas 2.2.3; SciPy 1.17.0; pypdf 5.9.0; pytesseract 0.3.13; FastAPI 0.128.2; Uvicorn 0.48.0; Pydantic 2.13.5; PyTorch 2.10.0+cpu. `transformers` is not installed and no pretrained Hugging Face checkpoint is cached.

1. The fine-tuned `prajjwal1/bert-tiny` (2-layer) encoder reaches 0.6832 public Macro-F1 — lower than the n-gram TF-IDF baseline (0.7303) on the 10-meeting test set, though higher on dev (0.7564). Reported honestly as a compact-model trade-off.
2. Task 3 human label verification remains pending.
3. The offline meeting classifier is weakest on FACT and DOCUMENT_STATUS; generated minutes are model-assisted outputs and must be reviewed, not treated as legal advice or verified minutes.
4. GraphRAG's selected three-query test is at a ceiling; more diverse graph evaluation is needed to establish general benefit.
5. The app is a local assignment prototype, not a production multi-tenant legal service. Do not deploy private client data without authentication, authorization, audit logging and security review.
6. Code, documentation and verification scripts were developed with AI assistance and then executed against the supplied dataset. The applicant must understand and be able to explain the implementation.

## 7. Submission checklist

The assignment asks for three separate deliverables: (1) the code ZIP with this report, (2) a 3-4 minute demo recorded against the running FastAPI app, and (3) one scanned PDF containing all ten numbered handwritten answers (2-4 lines each, citing actual code/artifact locations). The video and handwritten PDF are not created by this package. Record/write them yourself and verify that the submission links are accessible before submitting.
