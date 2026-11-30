from __future__ import annotations
from typing import Any, TypedDict, cast, Callable
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from langgraph.store.base import BaseStore
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from shared.stores import document_store, _DOC_NAMESPACE
from shared.utils import _rrf_merge, _extract_text, llm

router = APIRouter(prefix="/rag/hybrid", tags=["Hybrid RAG"])


class QueryState(TypedDict):
    query: str
    retrieved_chunks: list[Document]
    answer: str


def retrieve_node(state: QueryState, store: BaseStore) -> dict[str, list[Document]]:
    from shared.stores import _faiss_store, _bm25_retriever
    if not store.search(_DOC_NAMESPACE, limit=1) or _bm25_retriever is None:
        return {"retrieved_chunks": []}
    bm25_hits = _bm25_retriever.invoke(state["query"])
    if _faiss_store is not None:
        search = cast(Callable[[str, int], list[Document]], _faiss_store.similarity_search)
        faiss_hits = search(state["query"], 6)
        retrieved = _rrf_merge([bm25_hits, faiss_hits])
    else:
        retrieved = bm25_hits
    return {"retrieved_chunks": retrieved[:5]}


def generate_node(state: QueryState) -> dict[str, Any]:
    _llm = llm()
    context = "\n\n---\n\n".join(
        f"[Chunk {i + 1} | source: {doc.metadata.get('source', 'unknown')}]\n{doc.page_content}"
        for i, doc in enumerate(state["retrieved_chunks"])
    )
    messages = [
        SystemMessage(content=(
            "You are a RAG architecture expert. "
            "Answer the user's question using ONLY the context chunks below. "
            "Cite the chunk number(s) you draw from, e.g. '[Chunk 2]'. "
            "If the answer is not present in the context, respond with: "
            "'I don't know — the provided context does not cover this.'"
        )),
        HumanMessage(content=f"Context:\n{context}\n\nQuestion: {state['query']}"),
    ]
    response = _llm.invoke(messages)
    return {"answer": _extract_text(response.content)}


def _build_query_graph():
    from shared.stores import memory_store
    g = StateGraph(QueryState)
    g.add_node("retrieve", retrieve_node)
    g.add_node("generate", generate_node)
    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "generate")
    g.add_edge("generate", END)
    return g.compile(store=memory_store)


query_graph = _build_query_graph()


class QueryRequest(BaseModel):
    question: str


@router.post("/query")
async def hybrid_query(req: QueryRequest):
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
