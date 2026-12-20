"""HTTP-level matter-isolation, source access, and model-artifact tests for Vaidh v5."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402
import app as vaidh_app  # noqa: E402

A_TOKENS = [
    "a-cedar-741", "aster components", "horizon assemblies", "matter-a-petition",
    "matter-a-response", "matter-a-meeting", "demand letter",
    "no-dues certificate or full-and-final settlement", "inr 480,000 was paid",
]
B_TOKENS = ["malabar trading", "coastal devices", "matter-b-note", "matter-b-response", "160,000"]


def assert_no_tokens(obj: object, forbidden: list[str], label: str) -> None:
    text = json.dumps(obj).lower()
    for token in forbidden:
        assert token.lower() not in text, f"PRIVACY LEAK in {label}: found {token!r}"


def run_all_tests() -> None:
    client = TestClient(vaidh_app.app)

    # Every task endpoint is exercised through HTTP, not only direct Python calls.
    for matter in ("public", "matter-a", "matter-b"):
        for task in range(1, 6):
            response = client.get(f"/api/task/{task}", params={"matter_id": matter})
            assert response.status_code == 200, (task, matter, response.text)

    t1_pub = client.get("/api/task/1").json()
    t1_a = client.get("/api/task/1", params={"matter_id": "matter-a"}).json()
    t1_b = client.get("/api/task/1", params={"matter_id": "matter-b"}).json()
    assert len(t1_pub["client_registry"]) == 0
    assert len(t1_a["client_registry"]) == 3
    assert len(t1_b["client_registry"]) == 2
    assert_no_tokens(t1_pub, A_TOKENS + B_TOKENS, "task1 public")
    assert_no_tokens(t1_a, B_TOKENS, "task1 matter-a")
    assert_no_tokens(t1_b, A_TOKENS, "task1 matter-b")

    # Petition-derived Q10 must only appear in matter-a scope.
    for task in (2, 3):
        pub = client.get(f"/api/task/{task}").json()
        scope_b = client.get(f"/api/task/{task}", params={"matter_id": "matter-b"}).json()
        scope_a = client.get(f"/api/task/{task}", params={"matter_id": "matter-a"}).json()
        assert pub.get("petition_derived_question") is None
        assert scope_b.get("petition_derived_question") is None
        assert all(row["query_id"] != "Q10" for row in pub["per_query"])
        assert all(row["query_id"] != "Q10" for row in scope_b["per_query"])
        assert any(row["query_id"] == "Q10" for row in scope_a["per_query"])
        assert_no_tokens(pub, A_TOKENS + B_TOKENS, f"task{task} public")
        assert_no_tokens(scope_b, A_TOKENS + B_TOKENS, f"task{task} matter-b")

    # Task 4 sample errors, minutes and claim-check detail are private to A.
    for matter in ("public", "matter-b"):
        t4 = client.get("/api/task/4", params={"matter_id": matter}).json()
        assert t4["meeting_classifier"]["sample_errors"] == []
        assert t4["meeting_classifier"]["client_a_minutes"]["access"] == "denied"
        assert t4["claim_checks"]["access"] == "denied"
        assert_no_tokens(t4, A_TOKENS + B_TOKENS, f"task4 {matter}")
    t4_a = client.get("/api/task/4", params={"matter_id": "matter-a"}).json()
    assert "sections" in t4_a["meeting_classifier"]["client_a_minutes"]
    assert all(not row["evidence_exposed"] for row in t4_a["claim_checks"]["results"] if row["claim_id"] == "C07")

    # Task 5 and invoice workspace separation.
    t5_pub = client.get("/api/task/5").json()
    t5_b = client.get("/api/task/5", params={"matter_id": "matter-b"}).json()
    assert_no_tokens(t5_pub, A_TOKENS + B_TOKENS, "task5 public")
    assert_no_tokens(t5_b, ["a-cedar-741", "demand letter", "matter-a-meeting"], "task5 matter-b")
    assert client.get("/api/invoice").status_code == 403
    assert client.get("/api/invoice", params={"matter_id": "matter-a"}).status_code == 200
    inv_b = client.get("/api/invoice", params={"matter_id": "matter-b"}).json()
    assert inv_b["contains_a_cedar_741"] is False and inv_b["minutes_access"] == "denied"
    assert_no_tokens(inv_b, A_TOKENS, "invoice matter-b")
    assert client.get("/api/compare").status_code == 403
    assert client.get("/api/compare", params={"matter_id": "matter-b"}).status_code == 403
    assert client.get("/api/compare", params={"matter_id": "matter-a"}).status_code == 200

    # Source PDF endpoint is path-allowlisted and matter-aware.
    public_source = "data/raw_pdfs/statute-contract_source_en.pdf"
    private_source = "data/matters/matter-a/petition.pdf"
    assert client.get("/api/source", params={"source_file": public_source}).status_code == 200
    assert client.get("/api/source", params={"source_file": private_source}).status_code == 403
    assert client.get("/api/source", params={"source_file": private_source, "matter_id": "matter-a"}).status_code == 200
    assert client.get("/api/source", params={"source_file": private_source, "matter_id": "matter-b"}).status_code == 403
    assert client.get("/api/source", params={"source_file": "../../etc/passwd", "matter_id": "matter-a"}).status_code == 403

    # GraphRAG is integrated into live query answering when explicitly enabled.
    q = "What limit does Section 74 place on compensation for a contractual penalty?"
    off = client.get("/api/search", params={"q": q, "method": "hybrid", "top_k": 5, "use_graph": "false"})
    on = client.get("/api/search", params={"q": q, "method": "hybrid", "top_k": 5, "use_graph": "true"})
    assert off.status_code == 200 and on.status_code == 200
    assert off.json()["graph_used"] is False
    assert on.json()["graph_used"] is True
    assert "answer" in on.json() and "graph_paths" in on.json()

    # Checked-pair artifact is exposed for audit; expected row count is 72.
    pair_response = client.get("/api/task3/pairs")
    assert pair_response.status_code == 200
    pairs = pair_response.json()["pairs"]
    assert len(pairs) == 72
    assert len({r["row_id"] for r in pairs}) == 72

    # Checkpoints: three core models and the fine-tuned HF bert-tiny encoder all load.
    model_status = client.get("/api/model-status").json()["checkpoints"]
    assert model_status["reranker_pointwise_bce.json"]["loaded"] is True
    assert model_status["reranker_pairwise_ranknet.json"]["loaded"] is True
    assert model_status["meeting_role_classifier.npz"]["loaded"] is True
    assert model_status["pretrained_meeting_encoder"]["loaded"] is True

    # Offline HTML bundle is public-only and must not contain private evidence tokens.
    dashboard = ROOT / "Vaidh_Demo_Dashboard.html"
    html = dashboard.read_text(encoding="utf-8")
    json_start = html.rfind("DATA = ")
    assert json_start >= 0
    decoder = json.JSONDecoder()
    embedded, _ = decoder.raw_decode(html[json_start + len("DATA = "):])
    assert len(embedded["1"].get("client_registry", [])) == 0
    assert embedded["4"]["meeting_classifier"]["client_a_minutes"].get("access") == "denied"
    assert_no_tokens(embedded, A_TOKENS + B_TOKENS, "offline dashboard embedded data")

    print("ALL V6 HTTP, PRIVACY, SOURCE, GRAPHRAG, PAIR-ARTIFACT & CHECKPOINT TESTS PASSED")


if __name__ == "__main__":
    run_all_tests()
