from __future__ import annotations
from typing import Any
from langchain_core.documents import Document
from langchain_core.tools import tool
from langchain_community.retrievers import BM25Retriever
from langgraph.prebuilt import create_react_agent
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from shared.stores import document_store
from shared.utils import _dedup, llm

router = APIRouter(prefix="/rag/agentic", tags=["Agentic RAG"])

_SYSTEM_PROMPT = (
    "You are a helpful research assistant with access to a document search tool. "
    "Use the search_documents tool to retrieve relevant information before answering. "
    "You may call search_documents multiple times with different queries to gather comprehensive context. "
    "Always cite the sources you used in your final answer."
)


@tool
def search_documents(query: str) -> str:
    """Search the document store for chunks relevant to a query. Returns up to 4 chunks."""
    if not document_store:
        return "No documents available in the store."
    retriever = BM25Retriever.from_documents(document_store, k=4)
    chunks: list[Document] = _dedup(retriever.invoke(query))[:4]
    if not chunks:
        return "No relevant documents found."
    return "\n\n---\n\n".join(
        f"[Source: {c.metadata.get('source', 'unknown')}]\n{c.page_content}"
        for c in chunks
    )


def _build_agent():
    return create_react_agent(
        llm(),
        tools=[search_documents],
        prompt=_SYSTEM_PROMPT,
    )


class QueryRequest(BaseModel):
    question: str


@router.post("/query")
async def agentic_query(req: QueryRequest):
    if not document_store:
        raise HTTPException(status_code=400, detail="No documents ingested. POST to /rag/ingest first.")
    agent = _build_agent()
    result: dict[str, Any] = agent.invoke({"messages": [("user", req.question)]})
    messages = result.get("messages", [])
    final_answer = ""
    tool_calls_made = 0
    for msg in messages:
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            tool_calls_made += len(msg.tool_calls)
        if hasattr(msg, "content") and msg.content and not getattr(msg, "tool_calls", None):
            final_answer = msg.content if isinstance(msg.content, str) else str(msg.content)
    return {
        "answer": final_answer,
        "tool_calls_made": tool_calls_made,
    }
