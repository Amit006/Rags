from __future__ import annotations
from typing import TypedDict
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_community.retrievers import BM25Retriever
from langgraph.graph import StateGraph, START, END
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from shared.stores import document_store
from shared.utils import _extract_text, _dedup, llm

router = APIRouter(prefix="/rag/diagnostic", tags=["Diagnostic RAG"])

_GRADE_PROMPT = (
    "You are a retrieval quality grader. Given a question and a retrieved chunk, "
    "output ONLY one word: RELEVANT or IRRELEVANT. No explanation."
)

_HALLUCINATION_PROMPT = (
    "You are a faithfulness checker. Given a context and an answer, determine if the answer "
    "is fully grounded in the context with no fabricated facts. "
    "Output ONLY: FAITHFUL or HALLUCINATED. No explanation."
)


class DiagnosticState(TypedDict):
    query: str
    retrieved_chunks: list[Document]
    graded_chunks: list[Document]
    answer: str
    faithful: bool
    retrieval_score: float
    diagnostic_report: dict


def retrieve_node(state: DiagnosticState) -> dict:
    if not document_store:
        return {"retrieved_chunks": []}
    retriever = BM25Retriever.from_documents(document_store, k=6)
    return {"retrieved_chunks": _dedup(retriever.invoke(state["query"]))[:6]}


def grade_chunks_node(state: DiagnosticState) -> dict:
    _llm = llm()
    graded: list[Document] = []
    for chunk in state["retrieved_chunks"]:
        messages = [
            SystemMessage(content=_GRADE_PROMPT),
            HumanMessage(content=f"Question: {state['query']}\n\nChunk:\n{chunk.page_content}"),
        ]
        verdict = _extract_text(_llm.invoke(messages).content).strip().upper()
        if verdict == "RELEVANT":
            graded.append(chunk)
    retrieval_score = len(graded) / max(len(state["retrieved_chunks"]), 1)
    return {"graded_chunks": graded, "retrieval_score": retrieval_score}


def generate_node(state: DiagnosticState) -> dict:
    chunks = state["graded_chunks"] or state["retrieved_chunks"]
    if not chunks:
        return {"answer": "No relevant context found."}
    context = "\n\n---\n\n".join(
        f"[Source {i+1} | {c.metadata.get('source', 'unknown')}]\n{c.page_content}"
        for i, c in enumerate(chunks)
    )
    messages = [
        SystemMessage(content="Answer using ONLY the context below. Cite source numbers."),
        HumanMessage(content=f"Context:\n{context}\n\nQuestion: {state['query']}"),
    ]
    return {"answer": _extract_text(llm().invoke(messages).content)}


def check_faithfulness_node(state: DiagnosticState) -> dict:
    chunks = state["graded_chunks"] or state["retrieved_chunks"]
    context = "\n\n".join(c.page_content for c in chunks[:3])
    messages = [
        SystemMessage(content=_HALLUCINATION_PROMPT),
        HumanMessage(content=f"Context:\n{context}\n\nAnswer:\n{state['answer']}"),
    ]
    verdict = _extract_text(llm().invoke(messages).content).strip().upper()
    return {"faithful": verdict == "FAITHFUL"}


def build_report_node(state: DiagnosticState) -> dict:
    report = {
        "total_retrieved": len(state["retrieved_chunks"]),
        "relevant_after_grading": len(state["graded_chunks"]),
        "retrieval_precision": round(state["retrieval_score"], 2),
        "answer_faithful": state["faithful"],
        "diagnosis": (
            "OK" if state["faithful"] and state["retrieval_score"] >= 0.5
            else "RETRIEVAL_POOR" if state["retrieval_score"] < 0.5
            else "FAITHFULNESS_ISSUE"
        ),
    }
    return {"diagnostic_report": report}


def _build_query_graph():
    g = StateGraph(DiagnosticState)
    g.add_node("retrieve", retrieve_node)
    g.add_node("grade_chunks", grade_chunks_node)
    g.add_node("generate", generate_node)
    g.add_node("check_faithfulness", check_faithfulness_node)
    g.add_node("build_report", build_report_node)
    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "grade_chunks")
    g.add_edge("grade_chunks", "generate")
    g.add_edge("generate", "check_faithfulness")
    g.add_edge("check_faithfulness", "build_report")
    g.add_edge("build_report", END)
    return g.compile()


query_graph = _build_query_graph()


class QueryRequest(BaseModel):
    question: str


@router.post("/query")
async def diagnostic_query(req: QueryRequest):
    if not document_store:
        raise HTTPException(status_code=400, detail="No documents ingested. POST to /rag/ingest first.")
    result = query_graph.invoke({
        "query": req.question, "retrieved_chunks": [], "graded_chunks": [],
        "answer": "", "faithful": False, "retrieval_score": 0.0, "diagnostic_report": {},
    })
    return {
        "answer": result["answer"],
        "diagnostic_report": result["diagnostic_report"],
    }
