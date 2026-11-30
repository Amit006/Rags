"""Smoke tests for all RAG pipeline graphs and FastAPI routers.

Each test verifies:
  - The module imports without error
  - The compiled graph exists
  - The APIRouter is configured with the correct prefix
  - The graph runs end-to-end with mocked LLM calls (no real API calls)
"""
from __future__ import annotations
import types
from unittest.mock import MagicMock, patch
import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage


# ── Helpers ───────────────────────────────────────────────────────────────────

def _mock_llm_response(text: str = "mocked answer") -> MagicMock:
    mock = MagicMock()
    mock.invoke.return_value = AIMessage(content=text)
    return mock


def _make_doc(content: str, source: str = "test") -> Document:
    return Document(page_content=content, metadata={"source": source})


SAMPLE_DOCS = [_make_doc(f"chunk {i} about RAG retrieval systems") for i in range(5)]


# ── Shared store fixture ──────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def seed_shared_store():
    """Ensure shared document_store has at least some docs for every test."""
    import shared.stores as ss
    original = list(ss.document_store)
    if not ss.document_store:
        ss.add_documents(SAMPLE_DOCS)
    yield
    # Restore original state to avoid cross-test pollution
    ss.document_store.clear()
    ss.document_store.extend(original)


# ── Naive RAG ─────────────────────────────────────────────────────────────────

def test_naive_pipeline_imports_and_router():
    from naive.pipeline import query_graph, router
    assert query_graph is not None
    assert router.prefix == "/rag/naive"


def test_naive_pipeline_runs(monkeypatch):
    import naive.pipeline as np_
    monkeypatch.setattr(np_, "llm", lambda: _mock_llm_response("naive answer"))
    result = np_.query_graph.invoke({"query": "what is RAG?", "retrieved_chunks": [], "answer": ""})
    assert result["answer"] == "naive answer"
    assert len(result["retrieved_chunks"]) > 0


# ── Hybrid RAG ────────────────────────────────────────────────────────────────

def test_hybrid_pipeline_imports_and_router():
    from hybrid.pipeline import query_graph, router
    assert query_graph is not None
    assert router.prefix == "/rag/hybrid"


def test_hybrid_pipeline_runs(monkeypatch):
    import hybrid.pipeline as hp_
    monkeypatch.setattr(hp_, "llm", lambda: _mock_llm_response("hybrid answer"))
    result = hp_.query_graph.invoke({"query": "hybrid retrieval", "retrieved_chunks": [], "answer": ""})
    assert result["answer"] == "hybrid answer"


# ── Parent Document RAG ───────────────────────────────────────────────────────

def test_parent_document_pipeline_imports_and_router():
    from parent_document.pipeline import query_graph, parent_ingest_graph, router
    assert query_graph is not None
    assert parent_ingest_graph is not None
    assert router.prefix == "/rag/parent-document"


def test_parent_document_ingest_creates_children():
    from parent_document.pipeline import parent_ingest_graph, child_store, parent_store
    child_store.clear()
    parent_store.clear()
    result = parent_ingest_graph.invoke({
        "raw_text": "A" * 600,
        "metadata": {"source": "test_parent"},
        "parent_count": 0, "child_count": 0,
    })
    assert result["child_count"] > 0
    assert result["parent_count"] > 0


# ── Contextual Chunking RAG ───────────────────────────────────────────────────

def test_contextual_chunking_imports_and_router():
    from contextual_chunking.pipeline import query_graph, contextual_ingest_graph, router
    assert query_graph is not None
    assert router.prefix == "/rag/contextual"


# ── Query Rewriting RAG ───────────────────────────────────────────────────────

def test_query_rewriting_imports_and_router():
    from query_rewriting.pipeline import query_graph, router
    assert query_graph is not None
    assert router.prefix == "/rag/query-rewriting"


def test_query_rewriting_runs(monkeypatch):
    import query_rewriting.pipeline as qr_
    monkeypatch.setattr(qr_, "llm", lambda: _mock_llm_response("1. What is RAG?\n2. Retrieval augmented gen\n3. RAG systems"))
    result = qr_.query_graph.invoke({
        "query": "What is RAG?", "rewritten_queries": [], "retrieved_chunks": [], "answer": "",
    })
    assert len(result["rewritten_queries"]) >= 1


# ── HyDE RAG ─────────────────────────────────────────────────────────────────

def test_hyde_imports_and_router():
    from hyde.pipeline import query_graph, router
    assert query_graph is not None
    assert router.prefix == "/rag/hyde"


def test_hyde_runs_without_faiss(monkeypatch):
    import shared.stores as ss
    import hyde.pipeline as hyde_
    monkeypatch.setattr(ss, "_faiss_store", None)
    monkeypatch.setattr(hyde_, "llm", lambda: _mock_llm_response("hypothesis text"))
    result = hyde_.query_graph.invoke({
        "query": "test", "hypothesis": "", "retrieved_chunks": [], "answer": "",
    })
    assert result["hypothesis"] == "hypothesis text"
    assert result["retrieved_chunks"] == []


# ── Corrective RAG ────────────────────────────────────────────────────────────

def test_corrective_imports_and_router():
    from corrective.pipeline import query_graph, router
    assert query_graph is not None
    assert router.prefix == "/rag/corrective"


def test_corrective_runs_without_correction(monkeypatch):
    import corrective.pipeline as cr_
    responses = iter(["RELEVANT", "mocked corrective answer"])
    monkeypatch.setattr(cr_, "llm", lambda: _mock_llm_response(next(responses)))
    result = cr_.query_graph.invoke({
        "query": "test", "current_query": "test",
        "retrieved_chunks": [], "relevant_chunks": [],
        "corrections": 0, "answer": "", "grade": "",
    })
    assert result["answer"] != ""


# ── Self-RAG ──────────────────────────────────────────────────────────────────

def test_self_rag_imports_and_router():
    from self_rag.pipeline import query_graph, router
    assert query_graph is not None
    assert router.prefix == "/rag/self-rag"


# ── Agentic RAG ───────────────────────────────────────────────────────────────

def test_agentic_imports_and_router():
    from agentic.pipeline import router
    assert router.prefix == "/rag/agentic"


# ── Multi-Hop RAG ─────────────────────────────────────────────────────────────

def test_multi_hop_imports_and_router():
    from multi_hop.pipeline import query_graph, router
    assert query_graph is not None
    assert router.prefix == "/rag/multi-hop"


def test_multi_hop_stops_on_done(monkeypatch):
    import multi_hop.pipeline as mh_
    monkeypatch.setattr(mh_, "llm", lambda: _mock_llm_response("DONE"))
    result = mh_.query_graph.invoke({
        "query": "test", "hops_done": 0, "all_chunks": [], "bridge_entity": "", "answer": "",
    })
    assert result["bridge_entity"].upper() == "DONE" or result["hops_done"] >= 1


# ── Adaptive RAG ──────────────────────────────────────────────────────────────

def test_adaptive_imports_and_router():
    from adaptive.pipeline import query_graph, router
    assert query_graph is not None
    assert router.prefix == "/rag/adaptive"


def test_adaptive_classifies_simple(monkeypatch):
    import adaptive.pipeline as ad_
    responses = iter(["SIMPLE", "simple answer"])
    monkeypatch.setattr(ad_, "llm", lambda: _mock_llm_response(next(responses)))
    result = ad_.query_graph.invoke({
        "query": "What is BM25?", "complexity": "", "retrieved_chunks": [], "answer": "",
    })
    assert result["complexity"] == "SIMPLE"


# ── Diagnostic RAG ───────────────────────────────────────────────────────────

def test_diagnostic_imports_and_router():
    from diagnostic.pipeline import query_graph, router
    assert query_graph is not None
    assert router.prefix == "/rag/diagnostic"


def test_diagnostic_produces_report(monkeypatch):
    import diagnostic.pipeline as dg_
    # llm() is called once per node: grade_chunks → generate → check_faithfulness
    responses = iter(["RELEVANT", "mocked answer", "FAITHFUL"])
    monkeypatch.setattr(dg_, "llm", lambda: _mock_llm_response(next(responses)))
    result = dg_.query_graph.invoke({
        "query": "test", "retrieved_chunks": [], "graded_chunks": [],
        "answer": "", "faithful": False, "retrieval_score": 0.0, "diagnostic_report": {},
    })
    assert "diagnosis" in result["diagnostic_report"]
    assert result["faithful"] is True


# ── main.py sanity ────────────────────────────────────────────────────────────

def test_main_app_has_all_rag_routes():
    from fastapi.testclient import TestClient
    import main
    client = TestClient(main.app, raise_server_exceptions=False)
    response = client.get("/openapi.json")
    assert response.status_code == 200
    paths = set(response.json()["paths"].keys())
    expected = [
        "/rag/naive/query",
        "/rag/hybrid/query",
        "/rag/parent-document/ingest",
        "/rag/parent-document/query",
        "/rag/contextual/ingest",
        "/rag/contextual/query",
        "/rag/query-rewriting/query",
        "/rag/hyde/query",
        "/rag/corrective/query",
        "/rag/self-rag/query",
        "/rag/agentic/query",
        "/rag/multi-hop/query",
        "/rag/adaptive/query",
        "/rag/diagnostic/query",
        "/rag/ingest",
        "/rag/status",
    ]
    for path in expected:
        assert path in paths, f"Missing route in OpenAPI spec: {path}"
