from __future__ import annotations
from typing import TypedDict
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_community.retrievers import BM25Retriever
from langgraph.graph import StateGraph, START, END
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from shared.stores import document_store
from shared.utils import _extract_text, llm

router = APIRouter(prefix="/rag/naive", tags=["Naive RAG"])


class QueryState(TypedDict):
    query: str
    retrieved_chunks: list[Document]
    answer: str


def retrieve_node(state: QueryState) -> dict:
    if not document_store:
        return {"retrieved_chunks": []}
    retriever = BM25Retriever.from_documents(document_store, k=5)
    return {"retrieved_chunks": retriever.invoke(state["query"])}


def generate_node(state: QueryState) -> dict:
    chunks = state["retrieved_chunks"]
    if not chunks:
        return {"answer": "No relevant context found."}
    context = "\n\n---\n\n".join(
        f"[Chunk {i + 1} | source: {doc.metadata.get('source', 'unknown')}]\n{doc.page_content}"
        for i, doc in enumerate(chunks)
    )
    messages = [
        SystemMessage(content=(
            "Answer using ONLY the context below. Cite chunk numbers. "
            "If the answer is not in the context, say so."
        )),
        HumanMessage(content=f"Context:\n{context}\n\nQuestion: {state['query']}"),
    ]
    return {"answer": _extract_text(llm().invoke(messages).content)}


def _build_query_graph():
    g = StateGraph(QueryState)
    g.add_node("retrieve", retrieve_node)
    g.add_node("generate", generate_node)
    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "generate")
    g.add_edge("generate", END)
    return g.compile()


query_graph = _build_query_graph()


class QueryRequest(BaseModel):
    question: str


@router.post("/query")
async def naive_query(req: QueryRequest):
    if not document_store:
        raise HTTPException(status_code=400, detail="No documents ingested. POST to /rag/ingest first.")
    result = query_graph.invoke({"query": req.question, "retrieved_chunks": [], "answer": ""})
    return {
        "answer": result["answer"],
        "retrieved_chunks_count": len(result["retrieved_chunks"]),
        "retrieved_sources": [
            {"preview": c.page_content[:150] + "…", "source": c.metadata.get("source")}
            for c in result["retrieved_chunks"]
        ],
    }
