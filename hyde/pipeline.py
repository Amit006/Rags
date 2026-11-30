from __future__ import annotations
from typing import TypedDict, cast, Callable
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from shared.stores import document_store
from shared.utils import _extract_text, llm

router = APIRouter(prefix="/rag/hyde", tags=["HyDE RAG"])


class HyDEState(TypedDict):
    query: str
    hypothesis: str
    retrieved_chunks: list[Document]
    answer: str


def generate_hypothesis_node(state: HyDEState) -> dict:
    messages = [
        SystemMessage(content=(
            "Write a 2-3 sentence hypothetical passage that would directly answer the question. "
            "Write as if it were an excerpt from an authoritative document. "
            "Output ONLY the passage — no labels, no preamble."
        )),
        HumanMessage(content=f"Question: {state['query']}"),
    ]
    hypothesis = _extract_text(llm().invoke(messages).content).strip()
    return {"hypothesis": hypothesis}


def retrieve_node(state: HyDEState) -> dict:
    from shared.stores import _faiss_store
    if _faiss_store is None:
        return {"retrieved_chunks": []}
    search = cast(Callable[[str, int], list[Document]], _faiss_store.similarity_search)
    return {"retrieved_chunks": search(state["hypothesis"], 5)}


def generate_node(state: HyDEState) -> dict:
    chunks = state["retrieved_chunks"]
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


def _build_query_graph():
    g = StateGraph(HyDEState)
    g.add_node("generate_hypothesis", generate_hypothesis_node)
    g.add_node("retrieve", retrieve_node)
    g.add_node("generate", generate_node)
    g.add_edge(START, "generate_hypothesis")
    g.add_edge("generate_hypothesis", "retrieve")
    g.add_edge("retrieve", "generate")
    g.add_edge("generate", END)
    return g.compile()


query_graph = _build_query_graph()


class QueryRequest(BaseModel):
    question: str


@router.post("/query")
async def hyde_query(req: QueryRequest):
    if not document_store:
        raise HTTPException(status_code=400, detail="No documents ingested. POST to /rag/ingest first.")
    result = query_graph.invoke({
        "query": req.question, "hypothesis": "", "retrieved_chunks": [], "answer": "",
    })
    return {
        "answer": result["answer"],
        "hypothesis_used": result["hypothesis"],
        "retrieved_chunks_count": len(result["retrieved_chunks"]),
    }
