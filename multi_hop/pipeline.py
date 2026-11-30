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

router = APIRouter(prefix="/rag/multi-hop", tags=["Multi-Hop RAG"])

_MAX_HOPS = 3

_BRIDGE_PROMPT = (
    "Given the user question and the retrieved documents so far, extract ONE key entity, "
    "concept, or term that needs to be looked up further to fully answer the question. "
    "If no further lookup is needed, output exactly: DONE. "
    "Otherwise output ONLY the entity/concept to look up — no labels."
)

_SUFFICIENT_PROMPT = (
    "Given the user question and all retrieved context so far, can you answer the question fully? "
    "Output ONLY: YES or NO."
)


class MultiHopState(TypedDict):
    query: str
    hops_done: int
    all_chunks: list[Document]
    bridge_entity: str
    answer: str


def retrieve_node(state: MultiHopState) -> dict:
    if not document_store:
        return {"all_chunks": state["all_chunks"]}
    search_query = state["bridge_entity"] if state["bridge_entity"] and state["hops_done"] > 0 else state["query"]
    retriever = BM25Retriever.from_documents(document_store, k=4)
    new_chunks = _dedup(retriever.invoke(search_query))[:4]
    combined = _dedup(state["all_chunks"] + new_chunks)
    return {"all_chunks": combined}


def extract_bridge_node(state: MultiHopState) -> dict:
    _llm = llm()
    context = "\n\n".join(c.page_content for c in state["all_chunks"][:5])
    messages = [
        SystemMessage(content=_BRIDGE_PROMPT),
        HumanMessage(content=f"Question: {state['query']}\n\nContext so far:\n{context}"),
    ]
    bridge = _extract_text(_llm.invoke(messages).content).strip()
    return {"bridge_entity": bridge, "hops_done": state["hops_done"] + 1}


def generate_node(state: MultiHopState) -> dict:
    chunks = state["all_chunks"]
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


def should_continue_hopping(state: MultiHopState) -> Literal["retrieve", "generate"]:
    if state["bridge_entity"].upper() == "DONE":
        return "generate"
    if state["hops_done"] >= _MAX_HOPS:
        return "generate"
    return "retrieve"


def _build_query_graph():
    g = StateGraph(MultiHopState)
    g.add_node("retrieve", retrieve_node)
    g.add_node("extract_bridge", extract_bridge_node)
    g.add_node("generate", generate_node)
    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "extract_bridge")
    g.add_conditional_edges(
        "extract_bridge", should_continue_hopping,
        {"retrieve": "retrieve", "generate": "generate"},
    )
    g.add_edge("generate", END)
    return g.compile()


query_graph = _build_query_graph()


class QueryRequest(BaseModel):
    question: str


@router.post("/query")
async def multi_hop_query(req: QueryRequest):
    if not document_store:
        raise HTTPException(status_code=400, detail="No documents ingested. POST to /rag/ingest first.")
    result = query_graph.invoke({
        "query": req.question,
        "hops_done": 0,
        "all_chunks": [],
        "bridge_entity": "",
        "answer": "",
    })
    return {
        "answer": result["answer"],
        "hops_performed": result["hops_done"],
        "total_chunks_retrieved": len(result["all_chunks"]),
    }
