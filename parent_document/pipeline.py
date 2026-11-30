from __future__ import annotations
from typing import TypedDict
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_community.retrievers import BM25Retriever
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import StateGraph, START, END
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from shared.utils import _extract_text, _dedup, llm

router = APIRouter(prefix="/rag/parent-document", tags=["Parent Document RAG"])

parent_store: dict[str, Document] = {}
child_store: list[Document] = []


class ParentIngestState(TypedDict):
    raw_text: str
    metadata: dict
    parent_count: int
    child_count: int


def split_parent_child_node(state: ParentIngestState) -> dict:
    source = state["metadata"].get("source", "unknown")
    doc = Document(page_content=state["raw_text"], metadata=state["metadata"])
    parent_splitter = RecursiveCharacterTextSplitter(chunk_size=1024, chunk_overlap=100)
    child_splitter = RecursiveCharacterTextSplitter(chunk_size=128, chunk_overlap=20)
    parents = parent_splitter.split_documents([doc])
    child_count = 0
    for i, parent in enumerate(parents):
        parent_id = f"{source}__parent_{i}"
        parent_store[parent_id] = parent
        children = child_splitter.split_documents([parent])
        for child in children:
            child.metadata["parent_id"] = parent_id
            child_store.append(child)
            child_count += 1
    return {"parent_count": len(parents), "child_count": child_count}


def _build_parent_ingest_graph():
    g = StateGraph(ParentIngestState)
    g.add_node("split_parent_child", split_parent_child_node)
    g.add_edge(START, "split_parent_child")
    g.add_edge("split_parent_child", END)
    return g.compile()


parent_ingest_graph = _build_parent_ingest_graph()


class AdvancedQueryState(TypedDict):
    query: str
    rewritten_queries: list[str]
    retrieved_chunks: list[Document]
    final_chunks: list[Document]
    answer: str


def rewrite_query_node(state: AdvancedQueryState) -> dict:
    messages = [
        SystemMessage(content=(
            "Rewrite the user question into 3 distinct search queries covering acronyms, "
            "synonyms, and sub-questions. Output ONLY the 3 queries, one per line, "
            "numbered 1. 2. 3."
        )),
        HumanMessage(content=f"Original question: {state['query']}"),
    ]
    response = _extract_text(llm().invoke(messages).content).strip()
    queries = []
    for line in response.splitlines():
        line = line.strip()
        if line and line[0].isdigit() and ". " in line:
            queries.append(line.split(". ", 1)[1].strip())
    if state["query"] not in queries:
        queries.insert(0, state["query"])
    return {"rewritten_queries": queries[:4]}


def multi_retrieve_node(state: AdvancedQueryState) -> dict:
    if not child_store:
        return {"retrieved_chunks": []}
    retriever = BM25Retriever.from_documents(child_store, k=4)
    all_retrieved: list[Document] = []
    for q in state["rewritten_queries"]:
        all_retrieved.extend(retriever.invoke(q))
    return {"retrieved_chunks": _dedup(all_retrieved)[:8]}


def parent_lookup_node(state: AdvancedQueryState) -> dict:
    seen_parents: set[str] = set()
    parents: list[Document] = []
    for child in state["retrieved_chunks"]:
        pid = child.metadata.get("parent_id")
        if pid and pid not in seen_parents:
            parent_doc = parent_store.get(pid)
            if parent_doc:
                seen_parents.add(pid)
                parents.append(parent_doc)
    return {"final_chunks": parents if parents else state["retrieved_chunks"]}


def generate_node(state: AdvancedQueryState) -> dict:
    chunks = state.get("final_chunks") or state["retrieved_chunks"]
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
    g = StateGraph(AdvancedQueryState)
    g.add_node("rewrite_query", rewrite_query_node)
    g.add_node("multi_retrieve", multi_retrieve_node)
    g.add_node("parent_lookup", parent_lookup_node)
    g.add_node("generate", generate_node)
    g.add_edge(START, "rewrite_query")
    g.add_edge("rewrite_query", "multi_retrieve")
    g.add_edge("multi_retrieve", "parent_lookup")
    g.add_edge("parent_lookup", "generate")
    g.add_edge("generate", END)
    return g.compile()


query_graph = _build_query_graph()


class IngestRequest(BaseModel):
    text: str
    source: str = "unknown"


class QueryRequest(BaseModel):
    question: str


@router.post("/ingest")
async def parent_ingest(req: IngestRequest):
    result = parent_ingest_graph.invoke({
        "raw_text": req.text, "metadata": {"source": req.source},
        "parent_count": 0, "child_count": 0,
    })
    return {
        "technique": "parent_document_retrieval",
        "parent_chunks_created": result["parent_count"],
        "child_chunks_created": result["child_count"],
        "total_child_chunks": len(child_store),
        "total_parent_sections": len(parent_store),
    }


@router.post("/query")
async def parent_query(req: QueryRequest):
    if not child_store:
        raise HTTPException(
            status_code=400,
            detail="No documents ingested. POST to /rag/parent-document/ingest first.",
        )
    result = query_graph.invoke({
        "query": req.question, "rewritten_queries": [],
        "retrieved_chunks": [], "final_chunks": [], "answer": "",
    })
    return {
        "answer": result["answer"],
        "retrieved_child_chunks": len(result["retrieved_chunks"]),
        "final_parent_sections": len(result.get("final_chunks") or []),
    }
