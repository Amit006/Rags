from __future__ import annotations
from typing import TypedDict, Literal
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_community.retrievers import BM25Retriever
from langgraph.graph import StateGraph, START, END
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from shared.stores import document_store
from shared.utils import _extract_text, _dedup, llm

router = APIRouter(prefix="/rag/corrective", tags=["Corrective RAG"])

_MAX_CORRECTIONS = 2

_GRADE_PROMPT = (
    "You are a retrieval quality judge. Given a question and a retrieved chunk, "
    "output ONLY one word: RELEVANT or IRRELEVANT."
)

_REWRITE_PROMPT = (
    "The retrieved documents were not relevant to the question. "
    "Rewrite the question to be more specific and searchable. "
    "Output ONLY the rewritten question — no labels."
)


class CRAGState(TypedDict):
    query: str
    current_query: str
    retrieved_chunks: list[Document]
    relevant_chunks: list[Document]
    corrections: int
    answer: str
    grade: str


def retrieve_node(state: CRAGState) -> dict:
    if not document_store:
        return {"retrieved_chunks": []}
    retriever = BM25Retriever.from_documents(document_store, k=6)
    return {"retrieved_chunks": _dedup(retriever.invoke(state["current_query"]))[:6]}


def grade_node(state: CRAGState) -> dict:
    _llm = llm()
    relevant: list[Document] = []
    for chunk in state["retrieved_chunks"]:
        messages = [
            SystemMessage(content=_GRADE_PROMPT),
            HumanMessage(content=f"Question: {state['current_query']}\n\nChunk:\n{chunk.page_content}"),
        ]
        verdict = _extract_text(_llm.invoke(messages).content).strip().upper()
        if verdict == "RELEVANT":
            relevant.append(chunk)
    grade = "RELEVANT" if relevant else "IRRELEVANT"
    return {"relevant_chunks": relevant, "grade": grade}


def rewrite_node(state: CRAGState) -> dict:
    messages = [
        SystemMessage(content=_REWRITE_PROMPT),
        HumanMessage(content=f"Original question: {state['query']}\nFailed query: {state['current_query']}"),
    ]
    rewritten = _extract_text(llm().invoke(messages).content).strip()
    return {"current_query": rewritten, "corrections": state["corrections"] + 1}


def generate_node(state: CRAGState) -> dict:
    chunks = state["relevant_chunks"] or state["retrieved_chunks"]
    if not chunks:
        return {"answer": "No relevant context found after corrections."}
    context = "\n\n---\n\n".join(
        f"[Source {i+1} | {c.metadata.get('source', 'unknown')}]\n{c.page_content}"
        for i, c in enumerate(chunks)
    )
    messages = [
        SystemMessage(content="Answer using ONLY the context below. Cite source numbers."),
        HumanMessage(content=f"Context:\n{context}\n\nQuestion: {state['query']}"),
    ]
    return {"answer": _extract_text(llm().invoke(messages).content)}


def should_correct(state: CRAGState) -> Literal["rewrite", "generate"]:
    if state["grade"] == "IRRELEVANT" and state["corrections"] < _MAX_CORRECTIONS:
        return "rewrite"
    return "generate"


def _build_query_graph():
    g = StateGraph(CRAGState)
    g.add_node("retrieve", retrieve_node)
    g.add_node("grade", grade_node)
    g.add_node("rewrite", rewrite_node)
    g.add_node("generate", generate_node)
    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "grade")
    g.add_conditional_edges("grade", should_correct, {"rewrite": "rewrite", "generate": "generate"})
    g.add_edge("rewrite", "retrieve")
    g.add_edge("generate", END)
    return g.compile()


query_graph = _build_query_graph()


class QueryRequest(BaseModel):
    question: str


@router.post("/query")
async def corrective_query(req: QueryRequest):
    if not document_store:
        raise HTTPException(status_code=400, detail="No documents ingested. POST to /rag/ingest first.")
    result = query_graph.invoke({
        "query": req.question,
        "current_query": req.question,
        "retrieved_chunks": [],
        "relevant_chunks": [],
        "corrections": 0,
        "answer": "",
        "grade": "",
    })
    return {
        "answer": result["answer"],
        "corrections_made": result["corrections"],
        "final_query_used": result["current_query"],
        "relevant_chunks_count": len(result["relevant_chunks"]),
    }
