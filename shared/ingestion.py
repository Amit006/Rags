from __future__ import annotations
from typing import Any, TypedDict
from langchain_core.documents import Document
from langgraph.graph import StateGraph, START, END
from shared.stores import memory_store
from shared.utils import chunk_text


class IngestionState(TypedDict):
    raw_text: str
    metadata: dict[str, Any]
    chunks: list[Document]


def chunk_node(state: IngestionState) -> dict:
    chunks = chunk_text(state["raw_text"], state["metadata"])
    return {"chunks": chunks}


def _build_ingest_graph():
    g = StateGraph(IngestionState)
    g.add_node("chunk", chunk_node)
    g.add_edge(START, "chunk")
    g.add_edge("chunk", END)
    return g.compile(store=memory_store)


ingest_graph = _build_ingest_graph()
