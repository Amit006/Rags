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

router = APIRouter(prefix="/rag/self-rag", tags=["Self-RAG"])

_MAX_RETRIES = 2


class SelfRAGState(TypedDict):
    query: str
    retrieved_chunks: list[Document]
    answer: str
    is_relevant: bool
    is_supported: bool
    is_useful: bool
    retries: int


def retrieve_node(state: SelfRAGState) -> dict:
    if not document_store:
        return {"retrieved_chunks": []}
    retriever = BM25Retriever.from_documents(document_store, k=5)
    return {"retrieved_chunks": _dedup(retriever.invoke(state["query"]))[:5]}


def _yes_no(llm_instance, prompt: str, context: str) -> bool:
    messages = [
        SystemMessage(content=prompt),
        HumanMessage(content=context),
    ]
    answer = _extract_text(llm_instance.invoke(messages).content).strip().upper()
    return answer.startswith("YES")


def reflect_relevance_node(state: SelfRAGState) -> dict:
    _llm = llm()
    context = "\n\n".join(c.page_content for c in state["retrieved_chunks"][:3])
    is_rel = _yes_no(
        _llm,
        "Are the retrieved chunks relevant to answering the question? Output ONLY: YES or NO.",
        f"Question: {state['query']}\n\nChunks:\n{context}",
    )
    return {"is_relevant": is_rel}


def generate_node(state: SelfRAGState) -> dict:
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


def reflect_support_node(state: SelfRAGState) -> dict:
    _llm = llm()
    context = "\n\n".join(c.page_content for c in state["retrieved_chunks"][:3])
    is_sup = _yes_no(
        _llm,
        "Is the answer fully supported by the retrieved context, with no fabricated facts? Output ONLY: YES or NO.",
        f"Context:\n{context}\n\nAnswer:\n{state['answer']}",
    )
    return {"is_supported": is_sup}


def reflect_usefulness_node(state: SelfRAGState) -> dict:
    is_use = _yes_no(
        llm(),
        "Does the answer fully and directly address the question? Output ONLY: YES or NO.",
        f"Question: {state['query']}\n\nAnswer:\n{state['answer']}",
    )
    return {"is_useful": is_use}


def route_after_relevance(state: SelfRAGState) -> Literal["generate", "retrieve"]:
    if state["is_relevant"] or state["retries"] >= _MAX_RETRIES:
        return "generate"
    return "retrieve"


def route_after_support(state: SelfRAGState) -> Literal["reflect_usefulness", "generate"]:
    if state["is_supported"]:
        return "reflect_usefulness"
    if state["retries"] >= _MAX_RETRIES:
        return "reflect_usefulness"
    return "generate"


def route_after_usefulness(state: SelfRAGState) -> Literal[END]:  # type: ignore[valid-type]
    return END


def increment_retry(state: SelfRAGState) -> dict:
    return {"retries": state["retries"] + 1}


def _build_query_graph():
    g = StateGraph(SelfRAGState)
    g.add_node("retrieve", retrieve_node)
    g.add_node("reflect_relevance", reflect_relevance_node)
    g.add_node("generate", generate_node)
    g.add_node("reflect_support", reflect_support_node)
    g.add_node("reflect_usefulness", reflect_usefulness_node)
    g.add_node("increment_retry", increment_retry)
    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "reflect_relevance")
    g.add_conditional_edges(
        "reflect_relevance", route_after_relevance,
        {"generate": "generate", "retrieve": "increment_retry"},
    )
    g.add_edge("increment_retry", "retrieve")
    g.add_edge("generate", "reflect_support")
    g.add_conditional_edges(
        "reflect_support", route_after_support,
        {"reflect_usefulness": "reflect_usefulness", "generate": "generate"},
    )
    g.add_edge("reflect_usefulness", END)
    return g.compile()


query_graph = _build_query_graph()


class QueryRequest(BaseModel):
    question: str


@router.post("/query")
async def self_rag_query(req: QueryRequest):
    if not document_store:
        raise HTTPException(status_code=400, detail="No documents ingested. POST to /rag/ingest first.")
    result = query_graph.invoke({
        "query": req.question,
        "retrieved_chunks": [],
        "answer": "",
        "is_relevant": False,
        "is_supported": False,
        "is_useful": False,
        "retries": 0,
    })
    return {
        "answer": result["answer"],
        "reflection": {
            "is_relevant": result["is_relevant"],
            "is_supported": result["is_supported"],
            "is_useful": result["is_useful"],
            "retries": result["retries"],
        },
    }
