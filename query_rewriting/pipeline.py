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

router = APIRouter(prefix="/rag/query-rewriting", tags=["Query Rewriting RAG"])


class QueryState(TypedDict):
    query: str
    rewritten_queries: list[str]
    retrieved_chunks: list[Document]
    answer: str


def rewrite_node(state: QueryState) -> dict:
    messages = [
        SystemMessage(content=(
            "Rewrite the user question into 3 distinct search queries that cover different phrasings, "
            "synonyms, acronyms, and sub-aspects. Output ONLY the 3 queries, one per line, "
            "numbered 1. 2. 3. No extra text."
        )),
        HumanMessage(content=f"Original question: {state['query']}"),
    ]
    response = _extract_text(llm().invoke(messages).content).strip()
    queries: list[str] = []
    for line in response.splitlines():
        line = line.strip()
        if line and line[0].isdigit() and ". " in line:
            queries.append(line.split(". ", 1)[1].strip())
    if state["query"] not in queries:
        queries.insert(0, state["query"])
    return {"rewritten_queries": queries[:4]}


def multi_retrieve_node(state: QueryState) -> dict:
    if not document_store:
        return {"retrieved_chunks": []}
    retriever = BM25Retriever.from_documents(document_store, k=4)
    all_docs: list[Document] = []
    for q in state["rewritten_queries"]:
        all_docs.extend(retriever.invoke(q))
    return {"retrieved_chunks": _dedup(all_docs)[:8]}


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
    g.add_node("rewrite", rewrite_node)
    g.add_node("multi_retrieve", multi_retrieve_node)
    g.add_node("generate", generate_node)
    g.add_edge(START, "rewrite")
    g.add_edge("rewrite", "multi_retrieve")
    g.add_edge("multi_retrieve", "generate")
    g.add_edge("generate", END)
    return g.compile()


query_graph = _build_query_graph()


class QueryRequest(BaseModel):
    question: str


@router.post("/query")
async def query_rewriting_query(req: QueryRequest):
    if not document_store:
        raise HTTPException(status_code=400, detail="No documents ingested. POST to /rag/ingest first.")
    result = query_graph.invoke({
        "query": req.question, "rewritten_queries": [],
        "retrieved_chunks": [], "answer": "",
    })
    return {
        "answer": result["answer"],
        "rewritten_queries": result["rewritten_queries"],
        "retrieved_chunks_count": len(result["retrieved_chunks"]),
    }
