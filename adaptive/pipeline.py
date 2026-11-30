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

router = APIRouter(prefix="/rag/adaptive", tags=["Adaptive RAG"])

_CLASSIFY_PROMPT = (
    "Classify the question complexity as one of three levels. "
    "SIMPLE: a factual lookup answerable from a single chunk. "
    "MEDIUM: requires combining 2-3 pieces of information. "
    "COMPLEX: requires multi-step reasoning, comparison, or synthesis. "
    "Output ONLY one word: SIMPLE, MEDIUM, or COMPLEX."
)


class AdaptiveState(TypedDict):
    query: str
    complexity: str
    retrieved_chunks: list[Document]
    answer: str


def classify_node(state: AdaptiveState) -> dict:
    messages = [
        SystemMessage(content=_CLASSIFY_PROMPT),
        HumanMessage(content=f"Question: {state['query']}"),
    ]
    complexity = _extract_text(llm().invoke(messages).content).strip().upper()
    if complexity not in ("SIMPLE", "MEDIUM", "COMPLEX"):
        complexity = "MEDIUM"
    return {"complexity": complexity}


def simple_retrieve_node(state: AdaptiveState) -> dict:
    if not document_store:
        return {"retrieved_chunks": []}
    retriever = BM25Retriever.from_documents(document_store, k=2)
    return {"retrieved_chunks": retriever.invoke(state["query"])}


def medium_retrieve_node(state: AdaptiveState) -> dict:
    if not document_store:
        return {"retrieved_chunks": []}
    retriever = BM25Retriever.from_documents(document_store, k=5)
    return {"retrieved_chunks": _dedup(retriever.invoke(state["query"]))[:5]}


def complex_retrieve_node(state: AdaptiveState) -> dict:
    if not document_store:
        return {"retrieved_chunks": []}
    rewrite_messages = [
        SystemMessage(content=(
            "Break this complex question into 2 simpler sub-queries. "
            "Output ONLY the 2 queries, one per line, numbered 1. 2."
        )),
        HumanMessage(content=f"Question: {state['query']}"),
    ]
    response = _extract_text(llm().invoke(rewrite_messages).content).strip()
    sub_queries = []
    for line in response.splitlines():
        line = line.strip()
        if line and line[0].isdigit() and ". " in line:
            sub_queries.append(line.split(". ", 1)[1].strip())
    sub_queries.insert(0, state["query"])
    retriever = BM25Retriever.from_documents(document_store, k=4)
    all_chunks: list[Document] = []
    for q in sub_queries[:3]:
        all_chunks.extend(retriever.invoke(q))
    return {"retrieved_chunks": _dedup(all_chunks)[:8]}


def generate_node(state: AdaptiveState) -> dict:
    chunks = state["retrieved_chunks"]
    if not chunks:
        return {"answer": "No relevant context found."}
    context = "\n\n---\n\n".join(
        f"[Source {i+1} | {c.metadata.get('source', 'unknown')}]\n{c.page_content}"
        for i, c in enumerate(chunks)
    )
    tone_instructions = {
        "SIMPLE": "Be concise — one or two sentences.",
        "MEDIUM": "Be clear and complete. Cite 2-3 sources.",
        "COMPLEX": "Synthesize all relevant points. Cite sources throughout.",
    }.get(state["complexity"], "")
    messages = [
        SystemMessage(content=f"Answer using ONLY the context below. {tone_instructions}"),
        HumanMessage(content=f"Context:\n{context}\n\nQuestion: {state['query']}"),
    ]
    return {"answer": _extract_text(llm().invoke(messages).content)}


def route_by_complexity(state: AdaptiveState) -> Literal["simple_retrieve", "medium_retrieve", "complex_retrieve"]:
    complexity = state["complexity"]
    if complexity == "SIMPLE":
        return "simple_retrieve"
    if complexity == "COMPLEX":
        return "complex_retrieve"
    return "medium_retrieve"


def _build_query_graph():
    g = StateGraph(AdaptiveState)
    g.add_node("classify", classify_node)
    g.add_node("simple_retrieve", simple_retrieve_node)
    g.add_node("medium_retrieve", medium_retrieve_node)
    g.add_node("complex_retrieve", complex_retrieve_node)
    g.add_node("generate", generate_node)
    g.add_edge(START, "classify")
    g.add_conditional_edges(
        "classify", route_by_complexity,
        {
            "simple_retrieve": "simple_retrieve",
            "medium_retrieve": "medium_retrieve",
            "complex_retrieve": "complex_retrieve",
        },
    )
    g.add_edge("simple_retrieve", "generate")
    g.add_edge("medium_retrieve", "generate")
    g.add_edge("complex_retrieve", "generate")
    g.add_edge("generate", END)
    return g.compile()


query_graph = _build_query_graph()


class QueryRequest(BaseModel):
    question: str


@router.post("/query")
async def adaptive_query(req: QueryRequest):
    if not document_store:
        raise HTTPException(status_code=400, detail="No documents ingested. POST to /rag/ingest first.")
    result = query_graph.invoke({
        "query": req.question, "complexity": "", "retrieved_chunks": [], "answer": "",
    })
    return {
        "answer": result["answer"],
        "complexity_detected": result["complexity"],
        "retrieved_chunks_count": len(result["retrieved_chunks"]),
    }
