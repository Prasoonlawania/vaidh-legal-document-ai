"""Local FastAPI server for Vaidh — enforces strict global matter isolation across ALL endpoints."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse

from vaidh.config import MODELS_DIR, OUTPUTS_DIR, get_data_root
from vaidh.task2_retrieval import (
    HybridLegalIndex,
    apply_graph_expansion,
    build_small_knowledge_graph,
    load_corpus_and_queries,
    synthesize_grounded_answer,
)
from vaidh.task4_evidence import compare_client_a_accounts
from vaidh.task5_dependability import (
    ClientIsolatedWorkspace,
    simulate_failure_corrupt_file,
    simulate_failure_unavailable_model,
)

app = FastAPI(title="Vaidh — Legal Document Intelligence", version="4.0.0")
_STATE: dict = {}

MATTER_PATTERN = "^(public|matter-a|matter-b)$"
CLIENT_A_ONLY_QUERIES = {"Q10"}
GRAPH_DOC_IDS = [
    "statute-contract-extract",
    "statute-arbitration-extract",
    "statute-limitation-extract",
    "sc-796c056cd27c4167",
    "sc-7e4e483983b04ca5",
    "sc-2438a5933b0f5db1",
    "sc-efbf193a24e75f12",
    "sc-4c4284c9c3e39208",
    "sc-abaf0e20b5b849c1",
    "sc-8fcec41b4f558d04",
    "sc-cda23a965265eca6",
    "sc-ab2a746e4d3deaf9",
]


def _load_json(name: str) -> dict:
    p = OUTPUTS_DIR / name
    if not p.exists():
        raise HTTPException(status_code=503, detail=f"Missing {name}. Run `python3 scripts/run_all.py` first.")
    return json.loads(p.read_text(encoding="utf-8"))


def _get_index() -> HybridLegalIndex:
    if "index" not in _STATE:
        docs, _, _, _ = load_corpus_and_queries(get_data_root())
        _STATE["index"] = HybridLegalIndex(docs, dense_dim=128)
    return _STATE["index"]


def _get_graph() -> dict:
    """Build and cache the public-only knowledge graph used by live GraphRAG search."""
    if "graph" not in _STATE:
        _STATE["graph"] = build_small_knowledge_graph(_get_index(), GRAPH_DOC_IDS)
    return _STATE["graph"]


def _get_workspace() -> ClientIsolatedWorkspace:
    if "ws" not in _STATE:
        _STATE["ws"] = ClientIsolatedWorkspace()
    return _STATE["ws"]


def _load_model_checkpoints() -> dict:
    """Actually load saved model checkpoints from models/ to verify runtime availability."""
    status: dict = {}
    for name in ("reranker_pointwise_bce.json", "reranker_pairwise_ranknet.json"):
        p = MODELS_DIR / name
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            status[name] = {"loaded": True, "type": data.get("model_type", "linear"), "features": len(data.get("weights", []))}
        else:
            status[name] = {"loaded": False}
    npz_path = MODELS_DIR / "meeting_role_classifier.npz"
    vocab_path = MODELS_DIR / "meeting_role_vocab.json"
    if npz_path.exists() and vocab_path.exists():
        try:
            with np.load(npz_path) as arr:
                w = arr["W"]
                b = arr["b"]
                idf = arr["idf"]
                vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
            shape_ok = w.ndim == 2 and b.shape == (w.shape[1],) and idf.shape == (w.shape[0],)
            vocab_ok = len(vocab.get("vocab", {})) == w.shape[0] and len(vocab.get("labels", [])) == w.shape[1]
            status["meeting_role_classifier.npz"] = {
                "loaded": bool(shape_ok and vocab_ok),
                "keys": ["W", "b", "idf"],
                "weight_shape": list(w.shape),
                "vocabulary_size": len(vocab.get("vocab", {})),
                "label_count": len(vocab.get("labels", [])),
                "error": None if shape_ok and vocab_ok else "Checkpoint/vocabulary shapes are inconsistent.",
            }
        except Exception as exc:
            status["meeting_role_classifier.npz"] = {"loaded": False, "error": str(exc)}
    else:
        status["meeting_role_classifier.npz"] = {"loaded": False, "error": "Model weights or vocabulary file is missing."}
    pt_dir = MODELS_DIR / "pretrained_meeting_encoder"
    has_pretrained_weights = pt_dir.exists() and (pt_dir / "config.json").is_file() and any(
        (pt_dir / name).is_file() for name in ("model.safetensors", "pytorch_model.bin", "model.safetensors.index.json")
    )
    status["pretrained_meeting_encoder"] = {
        "loaded": bool(has_pretrained_weights),
        "note": "No pretrained checkpoint is included in this offline build. Run scripts/train_pretrained_meeting.py after installing requirements-pretrained.txt and downloading a supported base checkpoint.",
    }
    return status


def _scope_task1(raw: dict, matter_id: str) -> dict:
    """Return only public records plus documents belonging to the active matter_id."""
    scoped_registry = [
        r for r in raw.get("client_registry", [])
        if r.get("matter_id") == matter_id
    ]
    scoped_ner = {
        k: v for k, v in raw.get("ner_evaluation", {}).items()
        if matter_id != "public" and k.startswith(f"{matter_id}-")
    }
    return {
        "matter_scope": matter_id,
        "tesseract_langs_available": raw.get("tesseract_langs_available", []),
        "duplicate_check": raw.get("duplicate_check", {}),
        "public_pages": raw.get("public_pages", {}),
        "ocr_evaluation": raw.get("ocr_evaluation", {}),
        "client_registry": scoped_registry,
        "ner_evaluation": scoped_ner,
        "old_link_check": raw.get("old_link_check") if matter_id == "matter-a" else None,
        "limitations": raw.get("limitations", []),
    }


def _scope_task2(raw: dict, matter_id: str) -> dict:
    """Filter out Client A petition-derived Q10 outside matter-a."""
    if matter_id == "matter-a":
        return {"matter_scope": matter_id, **raw}
    filtered_pq = [q for q in raw.get("per_query", []) if q.get("query_id") not in CLIENT_A_ONLY_QUERIES]
    gr = raw.get("graph_rag", {})
    filtered_gr = {
        **gr,
        "per_query": [g for g in gr.get("per_query", []) if g.get("query_id") not in CLIENT_A_ONLY_QUERIES],
    }
    return {
        "matter_scope": matter_id,
        "index_coverage": raw.get("index_coverage"),
        "matching_rule": raw.get("matching_rule"),
        "petition_derived_question": None,
        "summary_metrics": raw.get("summary_metrics"),
        "per_query": filtered_pq,
        "graph_rag": filtered_gr,
        "restricted_queries_omitted": sorted(CLIENT_A_ONLY_QUERIES),
    }


def _scope_task3(raw: dict, matter_id: str) -> dict:
    """Filter out Client A petition-derived Q10 outside matter-a."""
    if matter_id == "matter-a":
        return {"matter_scope": matter_id, **raw}
    filtered_pq = [q for q in raw.get("per_query", []) if q.get("query_id") not in CLIENT_A_ONLY_QUERIES]
    return {
        "matter_scope": matter_id,
        **{k: v for k, v in raw.items() if k != "per_query"},
        "per_query": filtered_pq,
        "restricted_queries_omitted": sorted(CLIENT_A_ONLY_QUERIES),
    }


def _scope_task4(raw: dict, matter_id: str) -> dict:
    """Return public meeting-classifier metrics always; restrict Client A minutes, claims & sample_errors to matter-a."""
    mc = raw.get("meeting_classifier", {})
    public_mc = {k: v for k, v in mc.items() if k not in ("client_a_minutes", "sample_errors")}
    if matter_id == "matter-a":
        public_mc["client_a_minutes"] = mc.get("client_a_minutes")
        public_mc["sample_errors"] = mc.get("sample_errors", [])
        return {
            "matter_scope": matter_id,
            "comparison_v1": raw.get("comparison_v1"),
            "comparison_v2": raw.get("comparison_v2"),
            "claim_checks": raw.get("claim_checks"),
            "meeting_classifier": public_mc,
        }
    public_mc["client_a_minutes"] = {
        "access": "denied",
        "matter_scope": matter_id,
        "reason": "Client A meeting minutes, sample errors, and private payment claims are restricted to matter-a.",
    }
    public_mc["sample_errors"] = []
    return {
        "matter_scope": matter_id,
        "comparison_v1": None,
        "comparison_v2": None,
        "claim_checks": {
            "access": "denied",
            "matter_scope": matter_id,
            "reason": "Private matter-a claim verification records are not accessible from this matter scope.",
            "results": [],
        },
        "meeting_classifier": public_mc,
    }


def _scope_task5(raw: dict, matter_id: str) -> dict:
    """Expose benchmarks & failure diagnostics to all scopes; isolate client-specific records."""
    ci = raw.get("client_isolation", {})
    if matter_id == "matter-a":
        scoped_ci = {
            "access_scope": "matter-a",
            "scope_a": ci.get("scope_a"),
            "matter_b_excluded": True,
        }
        rev = raw.get("revision_switch")
    elif matter_id == "matter-b":
        scoped_ci = {
            "access_scope": "matter-b",
            "scope_b": ci.get("scope_b"),
            "scope_b_minutes_access": ci.get("scope_b_minutes_access"),
            "scope_b_excludes_a_cedar_741": bool(ci.get("scope_b_excludes_a_cedar_741", True)),
            "matter_a_excluded": True,
        }
        rev = {"access": "denied", "reason": "matter-a revision history is restricted to matter-a."}
    else:
        scoped_ci = {
            "access_scope": "public",
            "isolation_verified": bool(ci.get("scope_b_excludes_a_cedar_741", True)),
            "note": "Select matter-a or matter-b to inspect that client's authorized records only.",
        }
        rev = {"access": "denied", "reason": "Select matter-a to inspect matter-a revision history."}
    return {
        "matter_scope": matter_id,
        "client_isolation": scoped_ci,
        "revision_switch": rev,
        "simulated_failures": raw.get("simulated_failures"),
        "performance_benchmark": raw.get("performance_benchmark"),
    }


@app.get("/", response_class=HTMLResponse)
def home():
    html_path = Path(__file__).parent / "static" / "index.html"
    if html_path.exists():
        return FileResponse(html_path)
    return HTMLResponse("<h1>Vaidh API running</h1><p>Open /docs for endpoints.</p>")


@app.get("/api/source")
def api_source(
    source_file: str = Query(..., min_length=1),
    matter_id: str = Query("public", pattern=MATTER_PATTERN),
):
    """Open only a source PDF that belongs to the public or explicitly selected matter."""
    root = get_data_root().resolve()
    t1 = _load_json("task1_results.json")
    allowed = {
        item.get("source_file")
        for item in t1.get("public_pages", {}).values()
        if item.get("source_file")
    }
    allowed.update(
        row.get("source_file")
        for row in t1.get("client_registry", [])
        if row.get("matter_id") == matter_id and row.get("source_file")
    )
    if source_file not in allowed:
        raise HTTPException(status_code=403, detail="Source is not available in the selected matter scope.")
    candidate = (root / source_file).resolve()
    try:
        candidate.relative_to(root)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid source path.")
    if not candidate.is_file() or candidate.suffix.lower() != ".pdf":
        raise HTTPException(status_code=404, detail="Source PDF not found.")
    return FileResponse(
        candidate,
        media_type="application/pdf",
        filename=candidate.name,
        content_disposition_type="inline",
        headers={"X-Content-Type-Options": "nosniff"},
    )


@app.get("/api/task3/pairs")
def api_task3_pairs(question_id: Optional[str] = None):
    """Return the checked public question-passage labels for audit and review."""
    p = Path(__file__).parent / "artifacts" / "task3_checked_pairs.jsonl"
    if not p.is_file():
        raise HTTPException(status_code=503, detail="Task 3 checked-pairs artifact is missing.")
    rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    if question_id:
        rows = [row for row in rows if row.get("question_id") == question_id]
        if not rows:
            raise HTTPException(status_code=404, detail="Question ID not found.")
    return {
        "total_returned": len(rows),
        "label_review_note": "Labels and offsets are supplied as an auditable artifact; independent human review must be completed by the applicant before submission.",
        "pairs": rows,
    }


@app.get("/api/model-status")
def api_model_status():
    """Verify and report live loaded status of saved checkpoints in models/."""
    return {"checkpoints": _load_model_checkpoints()}


@app.get("/api/summary")
def api_summary():
    return _load_json("run_summary.json")


@app.get("/api/task/{task_num}")
def api_task(
    task_num: int,
    matter_id: str = Query("public", pattern=MATTER_PATTERN),
):
    if task_num not in (1, 2, 3, 4, 5):
        raise HTTPException(status_code=404, detail="Task must be 1..5")
    raw = _load_json(f"task{task_num}_results.json")
    if task_num == 1:
        return _scope_task1(raw, matter_id)
    if task_num == 2:
        return _scope_task2(raw, matter_id)
    if task_num == 3:
        return _scope_task3(raw, matter_id)
    if task_num == 4:
        return _scope_task4(raw, matter_id)
    return _scope_task5(raw, matter_id)


@app.get("/api/search")
def api_search(
    q: str = Query(..., min_length=2),
    method: str = Query("hybrid", pattern="^(sparse|dense|hybrid)$"),
    court: Optional[str] = None,
    decision_date_to: Optional[str] = None,
    document_type: Optional[str] = None,
    top_k: int = Query(5, ge=1, le=20),
    use_graph: bool = Query(False),
):
    idx = _get_index()
    spec = {
        "court": court or None,
        "decision_date_to": decision_date_to or None,
        "document_type": document_type or None,
    }
    # Search a larger seed pool when graph expansion is requested; ranking/evaluation
    # without GraphRAG remains unchanged when use_graph=False.
    seed_k = max(top_k, 20) if use_graph else top_k
    hits = idx.search(q, method=method, query_spec=spec, top_k=seed_k)
    graph_paths = []
    if use_graph and hits:
        hits, graph_paths = apply_graph_expansion(
            idx, _get_graph(), hits, spec, q, top_k=top_k
        )
    else:
        hits = hits[:top_k]
    ans = synthesize_grounded_answer(q, hits)
    top_score = float(hits[0]["score"]) if hits else 0.0
    if not hits:
        confidence = "insufficient_evidence"
    elif method == "sparse" and top_score < 2.0:
        confidence = "insufficient_evidence"
    elif method == "dense" and top_score < 0.20:
        confidence = "insufficient_evidence"
    elif method == "hybrid" and top_score < 0.012:
        confidence = "insufficient_evidence"
    else:
        confidence = "grounded"
    return {
        "query": q,
        "method": method,
        "filters": spec,
        "confidence": confidence,
        "graph_used": bool(use_graph),
        "graph_paths": graph_paths,
        "results": hits,
        "answer": ans,
    }


@app.get("/api/compare")
def api_compare(
    matter_id: str = Query("public", pattern=MATTER_PATTERN),
    version: str = Query("v2", pattern="^(v1|v2)$"),
):
    if matter_id != "matter-a":
        raise HTTPException(
            status_code=403,
            detail=f"Client A payment comparison is restricted to matter-a (requested scope: {matter_id}).",
        )
    return compare_client_a_accounts(response_version=version)


@app.get("/api/invoice")
def api_invoice(
    matter_id: str = Query("public", pattern=MATTER_PATTERN),
    version: str = Query("v2", pattern="^(v1|v2)$"),
):
    if matter_id == "public":
        raise HTTPException(
            status_code=403,
            detail="Explicit matter_id (matter-a or matter-b) is required to access private invoice records.",
        )
    ws = _get_workspace()
    inv = ws.query_invoice(matter_id, "INV-2026-017", response_version=version)
    t4 = _load_json("task4_results.json")
    minutes_access = ws.get_meeting_minutes(matter_id, t4["meeting_classifier"]["client_a_minutes"])
    return {**inv, "minutes_access": minutes_access["access"], "minutes_reason": minutes_access.get("reason")}


@app.get("/api/simulate/corrupt-pdf")
def api_sim_corrupt():
    return simulate_failure_corrupt_file()


@app.get("/api/simulate/missing-model")
def api_sim_missing_model():
    return simulate_failure_unavailable_model()
