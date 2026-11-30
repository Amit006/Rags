from __future__ import annotations
from typing import TypedDict
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_community.retrievers import BM25Retriever
from langgraph.graph import StateGraph, START, END
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from shared.utils import _extract_text, _dedup, llm, chunk_text

router = APIRouter(prefix="/rag/contextual", tags=["Contextual Chunking RAG"])

contextual_store: list[Document] = []


class ContextualIngestState(TypedDict):
    raw_text: str
    metadata: dict
    chunks_created: int


def contextual_chunk_node(state: ContextualIngestState) -> dict:
    base_chunks = chunk_text(state["raw_text"], state["metadata"])
    if not base_chunks:
        return {"chunks_created": 0}
    full_doc_summary_messages = [
        SystemMessage(content=(
            "Summarize this document in 2-3 sentences so individual chunks "
            "can be contextualised against it."
        )),
        HumanMessage(content=state["raw_text"][:4000]),
    ]
    doc_summary = _extract_text(llm().invoke(full_doc_summary_messages).content).strip()
    for chunk in base_chunks:
        context_messages = [
            SystemMessage(content=(
                "You are a document contextualiser. Given the document summary and a chunk, "
                "write a ONE-sentence context prefix that will make the chunk more findable. "
                "Output ONLY the prefix sentence — no quotes, no labels."
            )),
            HumanMessage(content=(
                f"Document summary: {doc_summary}\n\n"
                f"Chunk:\n{chunk.page_content}"
            )),
        ]
        prefix = _extract_text(llm().invoke(context_messages).content).strip()
        chunk.page_content = f"{prefix}\n\n{chunk.page_content}"
        chunk.metadata["contextualised"] = True
    contextual_store.extend(base_chunks)
    return {"chunks_created": len(base_chunks)}


def _build_ingest_graph():
    g = StateGraph(ContextualIngestState)
    g.add_node("contextual_chunk", contextual_chunk_node)
    g.add_edge(START, "contextual_chunk")
    g.add_edge("contextual_chunk", END)
    return g.compile()


contextual_ingest_graph = _build_ingest_graph()


class QueryState(TypedDict):
    query: str
    retrieved_chunks: list[Document]
    answer: str


def retrieve_node(state: QueryState) -> dict:
    if not contextual_store:
        return {"retrieved_chunks": []}
    retriever = BM25Retriever.from_documents(contextual_store, k=5)
    return {"retrieved_chunks": _dedup(retriever.invoke(state["query"]))[:5]}


def generate_node(state: QueryState) -> dict:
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
    g = StateGraph(QueryState)
    g.add_node("retrieve", retrieve_node)
    g.add_node("generate", generate_node)
    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "generate")
    g.add_edge("generate", END)
    return g.compile()


query_graph = _build_query_graph()


class IngestRequest(BaseModel):
    text: str
    source: str = "unknown"


class QueryRequest(BaseModel):
    question: str


@router.post("/ingest")
async def contextual_ingest(req: IngestRequest):
    result = contextual_ingest_graph.invoke({
        "raw_text": req.text, "metadata": {"source": req.source}, "chunks_created": 0,
    })
    return {
        "technique": "contextual_chunking",
        "chunks_created": result["chunks_created"],
        "total_chunks": len(contextual_store),
    }


@router.post("/query")
async def contextual_query(req: QueryRequest):
    if not contextual_store:
        raise HTTPException(
            status_code=400,
            detail="No documents ingested. POST to /rag/contextual/ingest first.",
        )
    result = query_graph.invoke({"query": req.question, "retrieved_chunks": [], "answer": ""})
    return {
        "answer": result["answer"],
        "retrieved_chunks_count": len(result["retrieved_chunks"]),
    }
