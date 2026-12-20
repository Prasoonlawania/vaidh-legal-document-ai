#!/usr/bin/env python3
"""Run the complete Vaidh 5-task Applied AI pipeline and save all artifacts."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from vaidh.config import OUTPUTS_DIR, get_data_root
from vaidh.task1_ingest import run_task1
from vaidh.task2_retrieval import run_task2
from vaidh.task3_reranker import run_task3
from vaidh.task4_evidence import run_task4
from vaidh.task5_dependability import run_task5


def main() -> None:
    t0 = time.perf_counter()
    data_root = get_data_root()
    print(f"[Vaidh] Data root: {data_root}")

    print("[Task 1] Ingesting PDFs, OCR fallback, dedup, versioning, NER, CER...")
    t1 = run_task1(data_root)
    (OUTPUTS_DIR / "task1_results.json").write_text(json.dumps(t1, indent=2, ensure_ascii=False), encoding="utf-8")

    print("[Task 2] Building full-corpus Sparse (BM25) + Dense (LSA-128) + Hybrid (RRF) + GraphRAG...")
    index, t2 = run_task2(data_root)
    # Save compact task2 JSON (without huge full candidate pool passage texts twice)
    t2_compact = {k: v for k, v in t2.items() if k != "candidate_pools"}
    (OUTPUTS_DIR / "task2_results.json").write_text(json.dumps(t2_compact, indent=2, ensure_ascii=False), encoding="utf-8")

    print("[Task 3] Building 72 checked train pairs, leakage audit, Pointwise vs Pairwise RankNet ablation...")
    t3 = run_task3(index, t2["candidate_pools"], data_root)
    (OUTPUTS_DIR / "task3_results.json").write_text(json.dumps(t3, indent=2, ensure_ascii=False), encoding="utf-8")

    print("[Task 4] Dynamic comparison, claim checks (C01-C09), contextual 12-role classifier & Client A minutes...")
    t4 = run_task4(data_root)
    (OUTPUTS_DIR / "task4_results.json").write_text(json.dumps(t4, indent=2, ensure_ascii=False), encoding="utf-8")

    print("[Task 5] Client isolation, revision switch, simulated failures & latency/RAM benchmark...")
    t5 = run_task5(index, t4["meeting_classifier"]["client_a_minutes"], data_root)
    (OUTPUTS_DIR / "task5_results.json").write_text(json.dumps(t5, indent=2, ensure_ascii=False), encoding="utf-8")

    elapsed = round(time.perf_counter() - t0, 2)
    summary = {
        "runtime_seconds": elapsed,
        "task1_dup_identical": t1["duplicate_check"]["identical_bytes"],
        "task1_ocr_en_cer_nfkc": t1["ocr_evaluation"]["controlled-ocr-en"].get("whitespace_nfkc", {}).get("cer_pct"),
        "task1_ner_petition_f1": t1["ner_evaluation"]["matter-a-petition@v1"]["f1"],
        "task1_ner_response_f1": t1["ner_evaluation"]["matter-a-response@v1"]["f1"],
        "task2_index": t2["index_coverage"],
        "task2_metrics": t2["summary_metrics"],
        "task2_graph_avg_off": t2["graph_rag"]["avg_off"],
        "task2_graph_avg_on": t2["graph_rag"]["avg_on"],
        "task3_audit": t3["dataset_audit"],
        "task3_val_mrr5": t3["ablation_design"]["validation_mrr5"],
        "task3_selected": t3["ablation_design"]["selected_preferred_model"],
        "task3_public_eval": t3["public_eval_summary"],
        "task4_claims_accuracy": t4["claim_checks"]["accuracy"],
        "task4_claims_far": t4["claim_checks"]["false_acceptance_rate"],
        "task4_claims_c03_c04": t4["claim_checks"]["counterfactual_c03_c04"],
        "task4_meeting_init_macro_f1": t4["meeting_classifier"]["initial_baseline_public_eval"]["macro_f1"],
        "task4_meeting_ft_macro_f1": t4["meeting_classifier"]["finetuned_public_eval"]["macro_f1"],
        "task4_meeting_ft_acc": t4["meeting_classifier"]["finetuned_public_eval"]["accuracy"],
        "task5_scope_b_excludes_a_cedar": t5["client_isolation"]["scope_b_excludes_a_cedar_741"],
        "task5_bench": t5["performance_benchmark"],
    }
    (OUTPUTS_DIR / "run_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print(f"\n[Vaidh] DONE in {elapsed}s")


if __name__ == "__main__":
    main()
