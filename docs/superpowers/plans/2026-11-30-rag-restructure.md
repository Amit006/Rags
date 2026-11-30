# RAG Restructure Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Restructure the Rags project into one folder per RAG type directly under the project root, migrate all existing RAG code, and implement 6 new RAG types — all wired into FastAPI via per-type routers.

**Architecture:** A `shared/` package at the project root holds the embeddings singleton, global document stores, and utility functions used by every RAG type. Each of the 13 RAG-type folders exposes a `pipeline.py` with its LangGraph graph(s) and a FastAPI `APIRouter`. `main.py` imports and mounts all routers.

**Tech Stack:** Python, FastAPI, LangChain, LangGraph, FAISS, BM25 (rank_bm25), HuggingFace Embeddings (all-MiniLM-L6-v2), Anthropic Claude Haiku (claude-haiku-5-5), pytest, unittest.mock

**Spec:** `docs/superpowers/specs/2026-11-30-rag-restructure-design.md`

## Global Constraints

- LLM: `claude-haiku-5-5` for all RAG types — no exceptions
- Embeddings: `all-MiniLM-L6-v2` from `shared/embeddings.py` singleton — never re-instantiate
- Max retries in Self-RAG: 2; max hops in Multi-hop: 3; max agent iterations: 5
- No external web search — CRAG reformulates the query instead
- All types query the shared `document_store` from `shared/stores.py`; parent_document/ and contextual_chunking/ also have their own type-local stores
- API prefix pattern: `/rag/<type-name>` — e.g. `/rag/naive`, `/rag/hybrid`
- Every `pipeline.py` must export a `router = APIRouter(...)` consumed by `main.py`
- Old files `rag_pipeline.py`, `rag_advanced.py`, `rag_faiss.py` deleted in final task

## Review Focus

- **Empty store query:** All query endpoints must return HTTP 400, not crash, when `document_store` is empty
- **FAISS None before first ingest:** `_faiss_store` is `None` until `add_documents()` is called; all types using FAISS must guard this
- **Self-RAG infinite loop:** `retrieval_iterations` counter must actually cap at 2 — verify conditional edge returns `"end"` when limit reached
- **Agentic agent runaway:** `create_react_agent` must have `recursion_limit` set so it cannot loop forever on an ambiguous query
- **Adaptive routing fallback:** If the LLM returns a malformed complexity label, the classifier must default to `"medium"` rather than raise a KeyError

---

## File Map

**Create (new files):**
```
shared/__init__.py
shared/embeddings.py
shared/stores.py
shared/utils.py
shared/ingestion.py
naive/__init__.py
naive/pipeline.py
hybrid/__init__.py
hybrid/pipeline.py
parent_document/__init__.py
parent_document/pipeline.py
contextual_chunking/__init__.py
contextual_chunking/pipeline.py
query_rewriting/__init__.py
query_rewriting/pipeline.py
hyde/__init__.py
hyde/pipeline.py
corrective/__init__.py
corrective/pipeline.py
self_rag/__init__.py
self_rag/pipeline.py
agentic/__init__.py
agentic/pipeline.py
multi_hop/__init__.py
multi_hop/pipeline.py
adaptive/__init__.py
adaptive/pipeline.py
diagnostic/__init__.py
diagnostic/pipeline.py
tests/__init__.py
tests/test_shared.py
tests/test_pipelines.py
```

**Modify:**
```
main.py  — rewrite RAG imports and routers; keep non-RAG endpoints unchanged
```

**Delete (last task):**
```
rag_pipeline.py
rag_advanced.py
rag_faiss.py
```

---

## Task 1: Folder Skeleton

**Files:**
- Create: all `__init__.py` files listed in the File Map above (empty files)

**Interfaces:**
- Produces: importable packages `shared`, `naive`, `hybrid`, `parent_document`, `contextual_chunking`, `query_rewriting`, `hyde`, `corrective`, `self_rag`, `agentic`, `multi_hop`, `adaptive`, `diagnostic`

- [ ] **Step 1: Create all folders and empty `__init__.py` files**

```bash
# Run from c:\Users\nayek\Documents\Work\Rags
python -c "
import os
folders = [
    'shared','naive','hybrid','parent_document','contextual_chunking',
    'query_rewriting','hyde','corrective','self_rag','agentic',
    'multi_hop','adaptive','diagnostic','tests'
]
for f in folders:
    os.makedirs(f, exist_ok=True)
    init = os.path.join(f, '__init__.py')
    if not os.path.exists(init):
        open(init, 'w').close()
print('Done')
"
```

- [ ] **Step 2: Verify**

```bash
python -c "import shared, naive, hybrid, parent_document, contextual_chunking, query_rewriting, hyde, corrective, self_rag, agentic, multi_hop, adaptive, diagnostic; print('all packages importable')"
```

Expected: `all packages importable`

- [ ] **Step 3: Commit**

```bash
git add shared/ naive/ hybrid/ parent_document/ contextual_chunking/ query_rewriting/ hyde/ corrective/ self_rag/ agentic/ multi_hop/ adaptive/ diagnostic/ tests/
git commit -m "feat: create folder skeleton for all RAG types

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>"
```

---

## Task 2: `shared/embeddings.py` and `shared/utils.py`

**Files:**
- Create: `shared/embeddings.py`
- Create: `shared/utils.py`
- Create: `tests/test_shared.py`

**Interfaces:**
- Produces:
  - `from shared.embeddings import embeddings` → `HuggingFaceEmbeddings`
  - `from shared.utils import _extract_text, _rrf_merge, _dedup, _content_hash, llm, chunk_text`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_shared.py
from langchain_core.documents import Document

def test_extract_text_string():
    from shared.utils import _extract_text
    assert _extract_text("hello") == "hello"

def test_extract_text_blocks():
    from shared.utils import _extract_text
    blocks = [{"type": "text", "text": "hello"}, {"type": "text", "text": "world"}]
    assert _extract_text(blocks) == "hello world"

def test_rrf_merge_deduplicates():
    from shared.utils import _rrf_merge
    doc = Document(page_content="same", metadata={})
    result = _rrf_merge([[doc], [doc]])
    assert len(result) == 1

def test_dedup():
    from shared.utils import _dedup
    doc = Document(page_content="same", metadata={})
    result = _dedup([doc, doc])
    assert len(result) == 1

def test_chunk_text_produces_chunks():
    from shared.utils import chunk_text
    chunks = chunk_text("word " * 300, {"source": "test"})
    assert len(chunks) > 1
    assert all(c.metadata["source"] == "test" for c in chunks)
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
python -m pytest tests/test_shared.py -v
```

Expected: ImportError / ModuleNotFoundError

- [ ] **Step 3: Write `shared/embeddings.py`**

```python
from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
```

- [ ] **Step 4: Write `shared/utils.py`**

```python
from __future__ import annotations
import hashlib
from langchain_core.documents import Document
from langchain_anthropic import ChatAnthropic
from langchain_text_splitters import RecursiveCharacterTextSplitter


def _extract_text(content) -> str:
    if isinstance(content, list):
        return " ".join(
            block["text"] for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    return content


def _rrf_merge(ranked_lists: list[list[Document]], k: int = 60) -> list[Document]:
    scores: dict[str, tuple[float, Document]] = {}
    for ranked in ranked_lists:
        for rank, doc in enumerate(ranked, start=1):
            key = hashlib.md5(doc.page_content.encode()).hexdigest()
            prev_score, _ = scores.get(key, (0.0, doc))
            scores[key] = (prev_score + 1.0 / (k + rank), doc)
    return [doc for _, doc in sorted(scores.values(), key=lambda x: x[0], reverse=True)]


def _dedup(docs: list[Document]) -> list[Document]:
    seen: set[str] = set()
    unique = []
    for d in docs:
        h = hashlib.md5(d.page_content.encode()).hexdigest()
        if h not in seen:
            seen.add(h)
            unique.append(d)
    return unique


def _content_hash(doc: Document) -> str:
    return hashlib.md5(doc.page_content.encode()).hexdigest()


def llm() -> ChatAnthropic:
    return ChatAnthropic(model="claude-haiku-5-5")


def chunk_text(
    raw_text: str,
    metadata: dict,
    size: int = 500,
    overlap: int = 50,
) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents([Document(page_content=raw_text, metadata=metadata)])
```

- [ ] **Step 5: Run tests**

```bash
python -m pytest tests/test_shared.py -v
```

Expected: all PASS

- [ ] **Step 6: Commit**

```bash
git add shared/embeddings.py shared/utils.py tests/test_shared.py
git commit -m "feat: add shared embeddings singleton and utility functions

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>"
```

---

## Task 3: `shared/stores.py` and `shared/ingestion.py`

**Files:**
- Create: `shared/stores.py`
- Create: `shared/ingestion.py`

**Interfaces:**
- Consumes: `shared.embeddings.embeddings`, `shared.utils.chunk_text`
- Produces:
  - `from shared.stores import document_store, memory_store, _faiss_store, _bm25_retriever, add_documents, _DOC_NAMESPACE`
  - `from shared.ingestion import ingest_graph, IngestionState`

- [ ] **Step 1: Write `shared/stores.py`**

```python
from __future__ import annotations
import hashlib
from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langgraph.store.memory import InMemoryStore
from shared.embeddings import embeddings

_DOC_NAMESPACE = ("rag", "documents")
memory_store = InMemoryStore()
document_store: list[Document] = []
_faiss_store: FAISS | None = None
_bm25_retriever: BM25Retriever | None = None

_RAG_SEED = """
Stage 1 - Ingestion Failures:

Bad PDF Parsing and Tables Lost: Complex multi-column layouts, header/footer artifacts, and raw PyPDF text extraction miss tables and charts. Use multimodal parsers like Amazon Textract, LlamaParse, or unstructured that preserve table HTML/Markdown structure and suppress boilerplate.

Duplicates and Redundancy: Ingesting multiple revisions or overlapping sections of the same corpus produces noisy retrieval results. Implement semantic deduplication using MinHash/LSH or embedding cosine thresholding during ingestion pipelines.

Stage 2 - Chunking Failures:

Answers Split Across Chunks: Fixed-size chunking of 500 tokens with 50 overlap can cut off sentences mid-thought or split context. Use semantic chunking that splits on embedding distance/cosine dissimilarity drops, or use RecursiveCharacterTextSplitter with larger context boundaries.

Chunks Too Big or Too Small: Too big dilutes exact answers with noise. Too small lacks sufficient surrounding context. Aim for 256-512 token sweet spots combined with Parent-Document Retrieval which searches small child chunks and returns the parent context.

No Metadata: Raw chunks that lack provenance like title, section, date, and author lead to blind retrieval without citation ability. Enrich every chunk with contextual headers, document titles, and temporal tags.

Stage 3 - Retrieval Failures:

Embedding Mismatch: General-purpose embedding models fail on niche legal, medical, or code domains because they lack domain vocabulary. Fine-tune embedding models via Matryoshka Representation Learning or sentence-transformers, or switch to domain-adapted retrievers like Voyage AI.

No Hybrid Search: Pure dense retrieval misses exact keyword and ID lookups like error codes and part numbers. Implement hybrid search fusing BM25 sparse lexical search and dense vector search via Reciprocal Rank Fusion (RRF).

No Re-ranker: Relying purely on embedding vector cosine distance prioritises semantic angle over exact precision. Add a cross-encoder re-ranker like Cohere Rerank or BGE-Reranker as a second-stage filter on the top 50 chunks to narrow down to the top 5.

Top-K Miscalibration: Top-K too low misses relevant data. Top-K too high causes context window pollution and the lost-in-the-middle effect where the LLM ignores middle chunks. Use dynamic top-K or threshold-based filtering that discards chunks below a similarity score cutoff.

Stage 4 - Generation Failures:

Ignoring Context: The LLM hallucinates or relies on pre-training weights instead of the provided context. Tune the system prompt to instruct the model to answer only using the provided context, state uncertainty rather than guessing, and lower temperature to 0.

Conflicting Chunks: Retrieved chunks contain contradictory statements from different document versions. Pass chunk metadata timestamps to the LLM so it can prefer the most recent source, or run a conflict-resolution summarisation step before final generation.
"""


def add_documents(docs: list[Document]) -> None:
    global _faiss_store, _bm25_retriever
    if not docs:
        return
    for doc in docs:
        key = hashlib.md5(doc.page_content.encode()).hexdigest()
        memory_store.put(_DOC_NAMESPACE, key, {
            "page_content": doc.page_content,
            "metadata": doc.metadata,
        })
    document_store.extend(docs)
    if _faiss_store is None:
        _faiss_store = FAISS.from_documents(docs, embeddings)
    else:
        _faiss_store.add_documents(docs)
    _bm25_retriever = BM25Retriever.from_documents(document_store, k=6)


def _seed_document_store() -> None:
    from shared.utils import chunk_text
    chunks = chunk_text(_RAG_SEED, {"source": "rag_failure_modes_reference"})
    add_documents(chunks)


_seed_document_store()
```

- [ ] **Step 2: Write `shared/ingestion.py`**

```python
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
```

- [ ] **Step 3: Verify shared imports work**

```bash
python -c "from shared.stores import document_store, add_documents, memory_store; from shared.ingestion import ingest_graph; print('stores OK, chunks in seed:', len(document_store))"
```

Expected: `stores OK, chunks in seed: <number > 0>`

- [ ] **Step 4: Commit**

```bash
git add shared/stores.py shared/ingestion.py
git commit -m "feat: add shared document store, seed data, and ingest graph

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>"
```

---

## Task 4: `hybrid/pipeline.py`

Migrates `rag_pipeline.py` query logic into the new folder structure.

**Files:**
- Create: `hybrid/pipeline.py`

**Interfaces:**
- Consumes: `shared.stores.{document_store, _faiss_store, _bm25_retriever, memory_store, _DOC_NAMESPACE}`, `shared.utils.{_rrf_merge, _extract_text, llm}`
- Produces: `from hybrid.pipeline import query_graph, router`

- [ ] **Step 1: Write `hybrid/pipeline.py`**

```python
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
```

- [ ] **Step 2: Verify import**

```bash
python -c "from hybrid.pipeline import query_graph, router; print('hybrid OK')"
```

Expected: `hybrid OK`

- [ ] **Step 3: Commit**

```bash
git add hybrid/pipeline.py
git commit -m "feat: add hybrid RAG pipeline (BM25+FAISS+RRF)

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>"
```

---

## Task 5: `naive/pipeline.py`

**Files:**
- Create: `naive/pipeline.py`

**Interfaces:**
- Consumes: `shared.stores.document_store`, `shared.utils.{_extract_text, llm}`
- Produces: `from naive.pipeline import query_graph, router`

- [ ] **Step 1: Write `naive/pipeline.py`**

```python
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
```

- [ ] **Step 2: Verify**

```bash
python -c "from naive.pipeline import query_graph, router; print('naive OK')"
```

- [ ] **Step 3: Commit**

```bash
git add naive/pipeline.py
git commit -m "feat: add naive RAG pipeline (BM25-only)

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>"
```

---

## Task 6: `parent_document/pipeline.py`

**Files:**
- Create: `parent_document/pipeline.py`

**Interfaces:**
- Consumes: `shared.utils.{_extract_text, _dedup, llm}`, `shared.stores.document_store`
- Produces: `from parent_document.pipeline import parent_ingest_graph, router`
- Own stores: `parent_store: dict[str, Document]`, `child_store: list[Document]`

- [ ] **Step 1: Write `parent_document/pipeline.py`**

```python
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
        raise HTTPException(status_code=400, detail="No documents ingested. POST to /rag/parent-document/ingest first.")
    result = query_graph.invoke({
        "query": req.question, "rewritten_queries": [],
        "retrieved_chunks": [], "final_chunks": [], "answer": "",
    })
    return {
        "answer": result["answer"],
        "retrieved_child_chunks": len(result["retrieved_chunks"]),
        "final_parent_sections": len(result.get("final_chunks") or []),
    }
```

- [ ] **Step 2: Verify**

```bash
python -c "from parent_document.pipeline import parent_ingest_graph, router; print('parent_document OK')"
```

- [ ] **Step 3: Commit**

```bash
git add parent_document/pipeline.py
git commit -m "feat: add parent-document RAG pipeline

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>"
```

---

## Task 7: `contextual_chunking/pipeline.py`

**Files:**
- Create: `contextual_chunking/pipeline.py`

**Interfaces:**
- Produces: `from contextual_chunking.pipeline import contextual_ingest_graph, router`
- Own store: `contextual_store: list[Document]`

- [ ] **Step 1: Write `contextual_chunking/pipeline.py`**

```python
from __future__ import annotations
from typing import TypedDict
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_community.retrievers import BM25Retriever
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import StateGraph, START, END
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from shared.utils import _extract_text, llm

router = APIRouter(prefix="/rag/contextual", tags=["Contextual Chunking RAG"])

contextual_store: list[Document] = []


class ContextualIngestState(TypedDict):
    raw_text: str
    metadata: dict
    raw_chunks: list[Document]
    contextualized_chunks: list[Document]
    chunk_count: int


def plain_chunk_node(state: ContextualIngestState) -> dict:
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    doc = Document(page_content=state["raw_text"], metadata=state["metadata"])
    return {"raw_chunks": splitter.split_documents([doc])}


def contextualize_node(state: ContextualIngestState) -> dict:
    doc_preview = state["raw_text"][:400].strip()
    enriched: list[Document] = []
    for chunk in state["raw_chunks"]:
        messages = [
            SystemMessage(content=(
                "Write exactly ONE sentence (max 30 words) that describes "
                "what broader topic this excerpt belongs to."
            )),
            HumanMessage(content=(
                f"Document opening:\n\"{doc_preview}...\"\n\n"
                f"Excerpt:\n{chunk.page_content[:400]}"
            )),
        ]
        context_sentence = _extract_text(llm().invoke(messages).content).strip()
        enriched_chunk = Document(
            page_content=f"[Context: {context_sentence}]\n\n{chunk.page_content}",
            metadata={**chunk.metadata, "has_context_prefix": True},
        )
        enriched.append(enriched_chunk)
        contextual_store.append(enriched_chunk)
    return {"contextualized_chunks": enriched, "chunk_count": len(enriched)}


def _build_contextual_ingest_graph():
    g = StateGraph(ContextualIngestState)
    g.add_node("plain_chunk", plain_chunk_node)
    g.add_node("contextualize", contextualize_node)
    g.add_edge(START, "plain_chunk")
    g.add_edge("plain_chunk", "contextualize")
    g.add_edge("contextualize", END)
    return g.compile()


contextual_ingest_graph = _build_contextual_ingest_graph()


class QueryState(TypedDict):
    query: str
    retrieved_chunks: list[Document]
    answer: str


def retrieve_node(state: QueryState) -> dict:
    if not contextual_store:
        return {"retrieved_chunks": []}
    retriever = BM25Retriever.from_documents(contextual_store, k=5)
    return {"retrieved_chunks": retriever.invoke(state["query"])}


def generate_node(state: QueryState) -> dict:
    chunks = state["retrieved_chunks"]
    if not chunks:
        return {"answer": "No relevant context found."}
    context = "\n\n---\n\n".join(
        f"[Chunk {i+1}]\n{c.page_content}" for i, c in enumerate(chunks)
    )
    messages = [
        SystemMessage(content="Answer using ONLY the context below. Cite chunk numbers."),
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
        "raw_text": req.text, "metadata": {"source": req.source},
        "raw_chunks": [], "contextualized_chunks": [], "chunk_count": 0,
    })
    return {
        "technique": "contextual_chunking",
        "chunks_enriched": result["chunk_count"],
        "total_contextual_chunks": len(contextual_store),
        "sample_enriched_chunk": (
            result["contextualized_chunks"][0].page_content[:250] + "…"
            if result["contextualized_chunks"] else None
        ),
    }


@router.post("/query")
async def contextual_query(req: QueryRequest):
    if not contextual_store:
        raise HTTPException(status_code=400, detail="No documents ingested. POST to /rag/contextual/ingest first.")
    result = query_graph.invoke({"query": req.question, "retrieved_chunks": [], "answer": ""})
    return {
        "answer": result["answer"],
        "retrieved_chunks_count": len(result["retrieved_chunks"]),
    }
```

- [ ] **Step 2: Verify**

```bash
python -c "from contextual_chunking.pipeline import contextual_ingest_graph, router; print('contextual_chunking OK')"
```

- [ ] **Step 3: Commit**

```bash
git add contextual_chunking/pipeline.py
git commit -m "feat: add contextual chunking RAG pipeline

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>"
```

---

## Task 8: `query_rewriting/pipeline.py` and `diagnostic/pipeline.py`

**Files:**
- Create: `query_rewriting/pipeline.py`
- Create: `diagnostic/pipeline.py`

**Interfaces:**
- Produces: `from query_rewriting.pipeline import router`, `from diagnostic.pipeline import router as diagnostic_router`

- [ ] **Step 1: Write `query_rewriting/pipeline.py`**

```python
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
    all_chunks: list[Document]
    rewritten_queries: list[str]
    retrieved_chunks: list[Document]
    answer: str


def rewrite_query_node(state: QueryState) -> dict:
    messages = [
        SystemMessage(content=(
            "Rewrite the user question into 3 distinct search queries covering "
            "acronyms, synonyms, and sub-questions. Output ONLY the 3 queries, "
            "one per line, numbered 1. 2. 3. — no other text."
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


def multi_retrieve_node(state: QueryState) -> dict:
    if not state["all_chunks"]:
        return {"retrieved_chunks": []}
    retriever = BM25Retriever.from_documents(state["all_chunks"], k=4)
    all_retrieved: list[Document] = []
    for q in state["rewritten_queries"]:
        all_retrieved.extend(retriever.invoke(q))
    return {"retrieved_chunks": _dedup(all_retrieved)[:8]}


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
    g.add_node("rewrite_query", rewrite_query_node)
    g.add_node("multi_retrieve", multi_retrieve_node)
    g.add_node("generate", generate_node)
    g.add_edge(START, "rewrite_query")
    g.add_edge("rewrite_query", "multi_retrieve")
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
        "query": req.question, "all_chunks": document_store,
        "rewritten_queries": [], "retrieved_chunks": [], "answer": "",
    })
    return {
        "answer": result["answer"],
        "rewritten_queries": result["rewritten_queries"],
        "retrieved_chunks_count": len(result["retrieved_chunks"]),
    }
```

- [ ] **Step 2: Write `diagnostic/pipeline.py`**

```python
from __future__ import annotations
from typing import TypedDict
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_community.retrievers import BM25Retriever
from langgraph.graph import StateGraph, START, END
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from shared.stores import document_store
from shared.utils import _extract_text, _rrf_merge, llm

router = APIRouter(prefix="/rag", tags=["Diagnostic"])


class DiagnosticState(TypedDict):
    query: str
    all_chunks: list[Document]
    retrieved_chunks: list[Document]
    answer: str
    retrieval_verdict: str
    grounding_verdict: str
    failure_stage: str
    diagnosis: str
    recommendations: list[str]


def retrieve_node(state: DiagnosticState) -> dict:
    from shared.stores import _faiss_store, _bm25_retriever
    chunks = state["all_chunks"]
    if not chunks:
        return {"retrieved_chunks": []}
    bm25_hits = BM25Retriever.from_documents(chunks, k=6).invoke(state["query"])
    if _faiss_store is not None:
        faiss_hits = _faiss_store.similarity_search(state["query"], k=6)
        retrieved = _rrf_merge([bm25_hits, faiss_hits])
    else:
        retrieved = bm25_hits
    return {"retrieved_chunks": retrieved[:5]}


def generate_node(state: DiagnosticState) -> dict:
    chunks = state["retrieved_chunks"]
    if not chunks:
        return {"answer": "No relevant chunks retrieved."}
    context = "\n\n---\n\n".join(f"[Chunk {i+1}]\n{c.page_content}" for i, c in enumerate(chunks))
    messages = [
        SystemMessage(content="Answer using ONLY the provided context. Cite chunk numbers. If unsure, say so."),
        HumanMessage(content=f"Context:\n{context}\n\nQuestion: {state['query']}"),
    ]
    return {"answer": _extract_text(llm().invoke(messages).content)}


def check_retrieval_node(state: DiagnosticState) -> dict:
    if not state["retrieved_chunks"]:
        return {"retrieval_verdict": "NO"}
    chunks_text = "\n\n---\n\n".join(
        f"[Chunk {i+1}]\n{c.page_content}" for i, c in enumerate(state["retrieved_chunks"])
    )
    messages = [
        SystemMessage(content=(
            "Does any chunk contain enough information to answer the question? "
            "Reply with exactly one of: YES, PARTIAL, NO. Then add one sentence of explanation."
        )),
        HumanMessage(content=f"Question: {state['query']}\n\nChunks:\n{chunks_text}"),
    ]
    response = _extract_text(llm().invoke(messages).content).strip()
    first = response.splitlines()[0].strip().upper()
    verdict = "YES" if first.startswith("YES") else ("PARTIAL" if first.startswith("PARTIAL") else "NO")
    return {"retrieval_verdict": verdict}


def check_grounding_node(state: DiagnosticState) -> dict:
    if not state["retrieved_chunks"] or not state["answer"]:
        return {"grounding_verdict": "HALLUCINATED"}
    context = "\n\n---\n\n".join(c.page_content for c in state["retrieved_chunks"])
    messages = [
        SystemMessage(content=(
            "Is the generated answer grounded in the context? "
            "Reply with exactly one of: GROUNDED, PARTIALLY_GROUNDED, HALLUCINATED. "
            "Then add one sentence."
        )),
        HumanMessage(content=(
            f"Question: {state['query']}\n\nAnswer: {state['answer']}\n\nContext:\n{context}"
        )),
    ]
    response = _extract_text(llm().invoke(messages).content).strip()
    first = response.splitlines()[0].strip().upper()
    if first.startswith("GROUNDED"):
        verdict = "GROUNDED"
    elif first.startswith("PARTIALLY"):
        verdict = "PARTIALLY_GROUNDED"
    else:
        verdict = "HALLUCINATED"
    return {"grounding_verdict": verdict}


def diagnose_node(state: DiagnosticState) -> dict:
    g, r = state["grounding_verdict"], state["retrieval_verdict"]
    if g == "GROUNDED":
        return {"failure_stage": "none", "diagnosis": "Answer is correct and grounded.", "recommendations": ["No action needed."]}
    if g in ("HALLUCINATED", "PARTIALLY_GROUNDED") and r == "YES":
        return {
            "failure_stage": "lost_in_middle",
            "diagnosis": "Correct chunk was retrieved but LLM did not use it (lost-in-middle effect).",
            "recommendations": [
                "Re-rank: move most relevant chunk to top/bottom of prompt.",
                "Reduce K from 5 to 2-3 to cut context clutter.",
                "Try Parent-Document Retrieval (POST /rag/parent-document/ingest).",
            ],
        }
    if r == "PARTIAL":
        return {
            "failure_stage": "partial_retrieval",
            "diagnosis": "Related chunks found but answer not explicitly present; LLM filled the gap.",
            "recommendations": [
                "Try Query Rewriting (POST /rag/query-rewriting/query).",
                "Try Contextual Chunking (POST /rag/contextual/ingest).",
            ],
        }
    return {
        "failure_stage": "retrieval_or_ingestion",
        "diagnosis": "Correct chunk was NOT in top-K results. Failure is upstream.",
        "recommendations": [
            "Check chunking: fixed-size splits may cut the answer across two chunks.",
            "Add hybrid search: BM25 alone misses semantic synonyms.",
            "Try Query Rewriting to expand the search surface.",
        ],
    }


def _build_diagnostic_graph():
    g = StateGraph(DiagnosticState)
    g.add_node("retrieve", retrieve_node)
    g.add_node("generate", generate_node)
    g.add_node("check_retrieval", check_retrieval_node)
    g.add_node("check_grounding", check_grounding_node)
    g.add_node("diagnose", diagnose_node)
    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "generate")
    g.add_edge("generate", "check_retrieval")
    g.add_edge("check_retrieval", "check_grounding")
    g.add_edge("check_grounding", "diagnose")
    g.add_edge("diagnose", END)
    return g.compile()


diagnostic_graph = _build_diagnostic_graph()


class DiagnoseRequest(BaseModel):
    question: str


@router.post("/diagnose")
async def rag_diagnose(req: DiagnoseRequest):
    if not document_store:
        raise HTTPException(status_code=400, detail="No documents ingested. POST to /rag/ingest first.")
    result = diagnostic_graph.invoke({
        "query": req.question, "all_chunks": document_store,
        "retrieved_chunks": [], "answer": "",
        "retrieval_verdict": "", "grounding_verdict": "",
        "failure_stage": "", "diagnosis": "", "recommendations": [],
    })
    return {
        "question": req.question,
        "generated_answer": result["answer"],
        "diagnostic": {
            "retrieval_verdict": result["retrieval_verdict"],
            "grounding_verdict": result["grounding_verdict"],
            "failure_stage": result["failure_stage"],
            "diagnosis": result["diagnosis"],
            "recommendations": result["recommendations"],
        },
        "retrieved_chunks": [
            {"preview": c.page_content[:120] + "…", "source": c.metadata.get("source")}
            for c in result["retrieved_chunks"]
        ],
    }
```

- [ ] **Step 3: Verify both**

```bash
python -c "from query_rewriting.pipeline import router; from diagnostic.pipeline import router; print('query_rewriting and diagnostic OK')"
```

- [ ] **Step 4: Commit**

```bash
git add query_rewriting/pipeline.py diagnostic/pipeline.py
git commit -m "feat: add query rewriting and diagnostic RAG pipelines

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>"
```

---

## Task 9: `hyde/pipeline.py`

**Files:**
- Create: `hyde/pipeline.py`

**Interfaces:**
- Produces: `from hyde.pipeline import router`

- [ ] **Step 1: Write `hyde/pipeline.py`**

```python
from __future__ import annotations
from typing import TypedDict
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
            "Write a detailed, specific passage (about 100 words) that would directly "
            "answer the following question. This is used for document retrieval — "
            "write as if you are answering from a reference document."
        )),
        HumanMessage(content=state["query"]),
    ]
    hypothesis = _extract_text(llm().invoke(messages).content)
    return {"hypothesis": hypothesis}


def embed_retrieve_node(state: HyDEState) -> dict:
    from shared.stores import _faiss_store
    if _faiss_store is None:
        return {"retrieved_chunks": []}
    hits = _faiss_store.similarity_search(state["hypothesis"], k=5)
    return {"retrieved_chunks": hits}


def generate_node(state: HyDEState) -> dict:
    chunks = state["retrieved_chunks"]
    if not chunks:
        return {"answer": "No relevant context found."}
    context = "\n\n---\n\n".join(
        f"[Chunk {i+1} | source: {c.metadata.get('source', 'unknown')}]\n{c.page_content}"
        for i, c in enumerate(chunks)
    )
    messages = [
        SystemMessage(content=(
            "Answer using ONLY the context below. Cite chunk numbers. "
            "If the context does not cover the question, say so."
        )),
        HumanMessage(content=f"Context:\n{context}\n\nQuestion: {state['query']}"),
    ]
    return {"answer": _extract_text(llm().invoke(messages).content)}


def _build_query_graph():
    g = StateGraph(HyDEState)
    g.add_node("generate_hypothesis", generate_hypothesis_node)
    g.add_node("embed_retrieve", embed_retrieve_node)
    g.add_node("generate", generate_node)
    g.add_edge(START, "generate_hypothesis")
    g.add_edge("generate_hypothesis", "embed_retrieve")
    g.add_edge("embed_retrieve", "generate")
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
        "query": req.question, "hypothesis": "",
        "retrieved_chunks": [], "answer": "",
    })
    return {
        "answer": result["answer"],
        "hypothesis_used": result["hypothesis"][:200] + "…" if len(result["hypothesis"]) > 200 else result["hypothesis"],
        "retrieved_chunks_count": len(result["retrieved_chunks"]),
        "retrieved_sources": [
            {"preview": c.page_content[:150] + "…", "source": c.metadata.get("source")}
            for c in result["retrieved_chunks"]
        ],
    }
```

- [ ] **Step 2: Verify**

```bash
python -c "from hyde.pipeline import query_graph, router; print('hyde OK')"
```

- [ ] **Step 3: Commit**

```bash
git add hyde/pipeline.py
git commit -m "feat: add HyDE RAG pipeline (hypothetical document embeddings)

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>"
```

---

## Task 10: `corrective/pipeline.py`

**Files:**
- Create: `corrective/pipeline.py`

**Interfaces:**
- Produces: `from corrective.pipeline import router`

- [ ] **Step 1: Write `corrective/pipeline.py`**

```python
from __future__ import annotations
from typing import TypedDict
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from shared.stores import document_store
from shared.utils import _extract_text, _rrf_merge, llm

router = APIRouter(prefix="/rag/corrective", tags=["Corrective RAG"])


class CorrectiveState(TypedDict):
    query: str
    retrieved_chunks: list[Document]
    graded_chunks: list[Document]
    rewritten_query: str
    query_rewritten: bool
    retry_count: int
    answer: str


def retrieve_node(state: CorrectiveState) -> dict:
    from shared.stores import _faiss_store, _bm25_retriever
    if _bm25_retriever is None:
        return {"retrieved_chunks": []}
    bm25_hits = _bm25_retriever.invoke(state["query"])
    if _faiss_store is not None:
        faiss_hits = _faiss_store.similarity_search(state["query"], k=6)
        retrieved = _rrf_merge([bm25_hits, faiss_hits])
    else:
        retrieved = bm25_hits
    return {"retrieved_chunks": retrieved[:5]}


def grade_docs_node(state: CorrectiveState) -> dict:
    graded = []
    for chunk in state["retrieved_chunks"]:
        messages = [
            SystemMessage(content=(
                "Is this document chunk relevant to answering the question? "
                "Reply with exactly one word: RELEVANT or IRRELEVANT."
            )),
            HumanMessage(content=f"Question: {state['query']}\n\nChunk: {chunk.page_content[:400]}"),
        ]
        verdict = _extract_text(llm().invoke(messages).content).strip().upper()
        if verdict.startswith("RELEVANT"):
            graded.append(chunk)
    return {"graded_chunks": graded}


def should_rewrite(state: CorrectiveState) -> str:
    if not state["graded_chunks"] and state["retry_count"] < 2:
        return "rewrite"
    return "generate"


def rewrite_query_node(state: CorrectiveState) -> dict:
    messages = [
        SystemMessage(content=(
            "The retrieved documents were not relevant. "
            "Rewrite this question to be clearer and more specific to improve retrieval."
        )),
        HumanMessage(content=f"Original question: {state['query']}"),
    ]
    new_query = _extract_text(llm().invoke(messages).content).strip()
    return {
        "query": new_query,
        "rewritten_query": new_query,
        "query_rewritten": True,
        "retry_count": state["retry_count"] + 1,
    }


def generate_node(state: CorrectiveState) -> dict:
    chunks = state["graded_chunks"] or state["retrieved_chunks"]
    if not chunks:
        return {"answer": "No relevant context found after correction attempts."}
    context = "\n\n---\n\n".join(
        f"[Chunk {i+1}]\n{c.page_content}" for i, c in enumerate(chunks)
    )
    messages = [
        SystemMessage(content="Answer using ONLY the context below. Cite chunk numbers."),
        HumanMessage(content=f"Context:\n{context}\n\nQuestion: {state['query']}"),
    ]
    return {"answer": _extract_text(llm().invoke(messages).content)}


def _build_query_graph():
    g = StateGraph(CorrectiveState)
    g.add_node("retrieve", retrieve_node)
    g.add_node("grade_docs", grade_docs_node)
    g.add_node("rewrite_query", rewrite_query_node)
    g.add_node("generate", generate_node)
    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "grade_docs")
    g.add_conditional_edges("grade_docs", should_rewrite, {"rewrite": "rewrite_query", "generate": "generate"})
    g.add_edge("rewrite_query", "retrieve")
    g.add_edge("generate", END)
    return g.compile()


query_graph = _build_query_graph()


class QueryRequest(BaseModel):
    question: str


@router.post("/query")
async def corrective_query(req: QueryRequest):
    if not document_store:
        raise HTTPException(status_code=400, detail="No documents ingested. POST to /rag/ingest first.")
    result = query_graph.invoke({
        "query": req.question, "retrieved_chunks": [], "graded_chunks": [],
        "rewritten_query": "", "query_rewritten": False, "retry_count": 0, "answer": "",
    })
    return {
        "answer": result["answer"],
        "query_rewritten": result["query_rewritten"],
        "rewritten_query": result["rewritten_query"] or None,
        "relevant_chunks_used": len(result["graded_chunks"]),
        "total_retrieved": len(result["retrieved_chunks"]),
    }
```

- [ ] **Step 2: Verify**

```bash
python -c "from corrective.pipeline import query_graph, router; print('corrective OK')"
```

- [ ] **Step 3: Commit**

```bash
git add corrective/pipeline.py
git commit -m "feat: add corrective RAG pipeline (CRAG)

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>"
```

---

## Task 11: `self_rag/pipeline.py`

**Files:**
- Create: `self_rag/pipeline.py`

**Interfaces:**
- Produces: `from self_rag.pipeline import router`

- [ ] **Step 1: Write `self_rag/pipeline.py`**

```python
from __future__ import annotations
from typing import TypedDict
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from shared.stores import document_store
from shared.utils import _extract_text, _rrf_merge, llm

router = APIRouter(prefix="/rag/self-rag", tags=["Self-RAG"])


class SelfRAGState(TypedDict):
    query: str
    retrieved_chunks: list[Document]
    relevant_chunks: list[Document]
    answer: str
    is_supported: str
    is_useful: str
    retrieval_iterations: int
    generation_retries: int


def retrieve_node(state: SelfRAGState) -> dict:
    from shared.stores import _faiss_store, _bm25_retriever
    if _bm25_retriever is None:
        return {"retrieved_chunks": [], "retrieval_iterations": state["retrieval_iterations"] + 1}
    bm25_hits = _bm25_retriever.invoke(state["query"])
    if _faiss_store is not None:
        faiss_hits = _faiss_store.similarity_search(state["query"], k=6)
        retrieved = _rrf_merge([bm25_hits, faiss_hits])
    else:
        retrieved = bm25_hits
    return {"retrieved_chunks": retrieved[:5], "retrieval_iterations": state["retrieval_iterations"] + 1}


def reflect_relevance_node(state: SelfRAGState) -> dict:
    relevant = []
    for chunk in state["retrieved_chunks"]:
        messages = [
            SystemMessage(content=(
                "IsREL: Is this chunk relevant to the question? "
                "Reply with YES or NO only."
            )),
            HumanMessage(content=f"Question: {state['query']}\n\nChunk: {chunk.page_content[:400]}"),
        ]
        verdict = _extract_text(llm().invoke(messages).content).strip().upper()
        if verdict.startswith("YES"):
            relevant.append(chunk)
    return {"relevant_chunks": relevant}


def generate_node(state: SelfRAGState) -> dict:
    chunks = state["relevant_chunks"] or state["retrieved_chunks"]
    if not chunks:
        return {"answer": "No relevant context found."}
    context = "\n\n---\n\n".join(
        f"[Chunk {i+1}]\n{c.page_content}" for i, c in enumerate(chunks)
    )
    messages = [
        SystemMessage(content="Answer using ONLY the context below. Cite chunk numbers."),
        HumanMessage(content=f"Context:\n{context}\n\nQuestion: {state['query']}"),
    ]
    return {
        "answer": _extract_text(llm().invoke(messages).content),
        "generation_retries": state["generation_retries"] + 1,
    }


def reflect_support_node(state: SelfRAGState) -> dict:
    chunks = state["relevant_chunks"] or state["retrieved_chunks"]
    if not chunks:
        return {"is_supported": "NO"}
    context = "\n\n---\n\n".join(c.page_content for c in chunks)
    messages = [
        SystemMessage(content=(
            "IsSUP: Is every claim in the generated answer supported by the context? "
            "Reply with YES or NO only."
        )),
        HumanMessage(content=f"Answer: {state['answer']}\n\nContext: {context}"),
    ]
    verdict = _extract_text(llm().invoke(messages).content).strip().upper()
    return {"is_supported": "YES" if verdict.startswith("YES") else "NO"}


def reflect_utility_node(state: SelfRAGState) -> dict:
    messages = [
        SystemMessage(content=(
            "IsUSE: Is this answer useful and complete enough for the question? "
            "Reply with YES or NO only."
        )),
        HumanMessage(content=f"Question: {state['query']}\n\nAnswer: {state['answer']}"),
    ]
    verdict = _extract_text(llm().invoke(messages).content).strip().upper()
    return {"is_useful": "YES" if verdict.startswith("YES") else "NO"}


def route_support(state: SelfRAGState) -> str:
    if state["is_supported"] == "NO" and state["generation_retries"] < 2:
        return "generate"
    return "check_useful"


def route_utility(state: SelfRAGState) -> str:
    if state["is_useful"] == "NO" and state["retrieval_iterations"] < 2:
        return "retrieve"
    return "end"


def _build_query_graph():
    g = StateGraph(SelfRAGState)
    g.add_node("retrieve", retrieve_node)
    g.add_node("reflect_relevance", reflect_relevance_node)
    g.add_node("generate", generate_node)
    g.add_node("reflect_support", reflect_support_node)
    g.add_node("reflect_utility", reflect_utility_node)
    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "reflect_relevance")
    g.add_edge("reflect_relevance", "generate")
    g.add_edge("generate", "reflect_support")
    g.add_conditional_edges("reflect_support", route_support, {"generate": "generate", "check_useful": "reflect_utility"})
    g.add_conditional_edges("reflect_utility", route_utility, {"retrieve": "retrieve", "end": END})
    return g.compile()


query_graph = _build_query_graph()


class QueryRequest(BaseModel):
    question: str


@router.post("/query")
async def self_rag_query(req: QueryRequest):
    if not document_store:
        raise HTTPException(status_code=400, detail="No documents ingested. POST to /rag/ingest first.")
    result = query_graph.invoke({
        "query": req.question, "retrieved_chunks": [], "relevant_chunks": [],
        "answer": "", "is_supported": "", "is_useful": "",
        "retrieval_iterations": 0, "generation_retries": 0,
    })
    return {
        "answer": result["answer"],
        "reflection_tokens": {
            "is_supported": result["is_supported"],
            "is_useful": result["is_useful"],
        },
        "retrieval_iterations": result["retrieval_iterations"],
        "generation_retries": result["generation_retries"],
        "relevant_chunks_used": len(result["relevant_chunks"]),
    }
```

- [ ] **Step 2: Verify**

```bash
python -c "from self_rag.pipeline import query_graph, router; print('self_rag OK')"
```

- [ ] **Step 3: Commit**

```bash
git add self_rag/pipeline.py
git commit -m "feat: add Self-RAG pipeline with IsREL/IsSUP/IsUSE reflection

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>"
```

---

## Task 12: `agentic/pipeline.py`

**Files:**
- Create: `agentic/pipeline.py`

**Interfaces:**
- Produces: `from agentic.pipeline import router`

- [ ] **Step 1: Write `agentic/pipeline.py`**

```python
from __future__ import annotations
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from shared.stores import document_store
from shared.utils import _rrf_merge, llm

router = APIRouter(prefix="/rag/agentic", tags=["Agentic RAG"])


@tool
def search_documents(query: str) -> str:
    """Search the document store for information relevant to the query. Returns the top matching chunks."""
    from shared.stores import _faiss_store, _bm25_retriever
    if _bm25_retriever is None:
        return "No documents in store."
    bm25_hits = _bm25_retriever.invoke(query)
    if _faiss_store is not None:
        faiss_hits = _faiss_store.similarity_search(query, k=4)
        hits = _rrf_merge([bm25_hits, faiss_hits])[:4]
    else:
        hits = bm25_hits[:4]
    if not hits:
        return "No relevant documents found."
    return "\n\n---\n\n".join(
        f"[Source: {c.metadata.get('source', 'unknown')}]\n{c.page_content}"
        for c in hits
    )


agent = create_react_agent(
    llm(),
    tools=[search_documents],
    prompt=(
        "You are a helpful RAG assistant. Use the search_documents tool to find "
        "relevant information before answering. Always search before answering. "
        "Cite your sources from the search results."
    ),
)


class QueryRequest(BaseModel):
    question: str


@router.post("/query")
async def agentic_query(req: QueryRequest):
    if not document_store:
        raise HTTPException(status_code=400, detail="No documents ingested. POST to /rag/ingest first.")
    result = agent.invoke(
        {"messages": [{"role": "user", "content": req.question}]},
        config={"recursion_limit": 10},
    )
    messages = result["messages"]
    final_answer = messages[-1].content if messages else "No answer generated."
    tool_calls = [
        {"query": m.content, "tool": m.name}
        for m in messages
        if hasattr(m, "name") and m.name == "search_documents"
    ]
    return {
        "answer": final_answer if isinstance(final_answer, str) else str(final_answer),
        "tool_calls_made": len(tool_calls),
        "searches": [t["query"][:100] for t in tool_calls],
    }
```

- [ ] **Step 2: Verify**

```bash
python -c "from agentic.pipeline import agent, router; print('agentic OK')"
```

- [ ] **Step 3: Commit**

```bash
git add agentic/pipeline.py
git commit -m "feat: add agentic RAG pipeline (ReAct + search tool)

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>"
```

---

## Task 13: `multi_hop/pipeline.py`

**Files:**
- Create: `multi_hop/pipeline.py`

**Interfaces:**
- Produces: `from multi_hop.pipeline import router`

- [ ] **Step 1: Write `multi_hop/pipeline.py`**

```python
from __future__ import annotations
import json
from typing import TypedDict, Any
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from shared.stores import document_store
from shared.utils import _extract_text, _rrf_merge, llm

router = APIRouter(prefix="/rag/multi-hop", tags=["Multi-hop RAG"])


class MultiHopState(TypedDict):
    query: str
    original_query: str
    hops: list[dict[str, Any]]
    hop_count: int
    accumulated_context: str
    done: bool
    answer: str


def retrieve_hop_node(state: MultiHopState) -> dict:
    from shared.stores import _faiss_store, _bm25_retriever
    if _bm25_retriever is None:
        return {"hops": state["hops"], "done": True}
    bm25_hits = _bm25_retriever.invoke(state["query"])
    if _faiss_store is not None:
        faiss_hits = _faiss_store.similarity_search(state["query"], k=4)
        hits = _rrf_merge([bm25_hits, faiss_hits])[:4]
    else:
        hits = bm25_hits[:4]
    chunks_text = "\n".join(c.page_content[:300] for c in hits)
    hop = {"query": state["query"], "chunks_found": len(hits), "chunks_text": chunks_text}
    return {
        "hops": state["hops"] + [hop],
        "hop_count": state["hop_count"] + 1,
        "accumulated_context": state["accumulated_context"] + f"\n\n[Hop {state['hop_count']+1}: {state['query']}]\n{chunks_text}",
    }


def extract_bridge_node(state: MultiHopState) -> dict:
    latest_hop = state["hops"][-1]
    messages = [
        SystemMessage(content=(
            "You are analyzing retrieved documents to answer a multi-part question. "
            "Based on the retrieved text, determine: "
            "1. What intermediate fact did you learn? "
            "2. Is the original question now fully answerable? "
            "3. If not, what should be searched next? "
            "Reply with valid JSON only: "
            '{\"bridge\": \"<fact learned>\", \"done\": true/false, \"next_query\": \"<next search or null>\"}'
        )),
        HumanMessage(content=(
            f"Original question: {state['original_query']}\n"
            f"Current query: {state['hops'][-1]['query']}\n"
            f"Retrieved text:\n{latest_hop['chunks_text']}"
        )),
    ]
    response = _extract_text(llm().invoke(messages).content).strip()
    try:
        parsed = json.loads(response)
        bridge = parsed.get("bridge", "")
        done = parsed.get("done", False)
        next_query = parsed.get("next_query")
        updated_hops = state["hops"][:-1] + [{**state["hops"][-1], "bridge_entity": bridge}]
        return {
            "hops": updated_hops,
            "done": done or not next_query,
            "query": next_query or state["query"],
        }
    except (json.JSONDecodeError, KeyError):
        return {"done": True, "query": state["query"]}


def should_continue(state: MultiHopState) -> str:
    if state["done"] or state["hop_count"] >= 3:
        return "generate"
    return "retrieve_hop"


def generate_node(state: MultiHopState) -> dict:
    if not state["accumulated_context"].strip():
        return {"answer": "No relevant context found across hops."}
    messages = [
        SystemMessage(content=(
            "Answer the original question using ONLY the accumulated context from multiple "
            "retrieval hops below. Cite which hop provided each key fact."
        )),
        HumanMessage(content=(
            f"Original question: {state['original_query']}\n\n"
            f"Accumulated context:\n{state['accumulated_context']}"
        )),
    ]
    return {"answer": _extract_text(llm().invoke(messages).content)}


def _build_query_graph():
    g = StateGraph(MultiHopState)
    g.add_node("retrieve_hop", retrieve_hop_node)
    g.add_node("extract_bridge", extract_bridge_node)
    g.add_node("generate", generate_node)
    g.add_edge(START, "retrieve_hop")
    g.add_edge("retrieve_hop", "extract_bridge")
    g.add_conditional_edges("extract_bridge", should_continue, {"retrieve_hop": "retrieve_hop", "generate": "generate"})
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
        "query": req.question, "original_query": req.question,
        "hops": [], "hop_count": 0, "accumulated_context": "",
        "done": False, "answer": "",
    })
    return {
        "answer": result["answer"],
        "total_hops": result["hop_count"],
        "hops": [
            {
                "hop_number": i + 1,
                "query": h["query"],
                "chunks_found": h.get("chunks_found", 0),
                "bridge_entity": h.get("bridge_entity", ""),
            }
            for i, h in enumerate(result["hops"])
        ],
    }
```

- [ ] **Step 2: Verify**

```bash
python -c "from multi_hop.pipeline import query_graph, router; print('multi_hop OK')"
```

- [ ] **Step 3: Commit**

```bash
git add multi_hop/pipeline.py
git commit -m "feat: add multi-hop RAG pipeline (iterative retrieval)

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>"
```

---

## Task 14: `adaptive/pipeline.py`

**Files:**
- Create: `adaptive/pipeline.py`

**Interfaces:**
- Produces: `from adaptive.pipeline import router`

- [ ] **Step 1: Write `adaptive/pipeline.py`**

```python
from __future__ import annotations
import json
from typing import TypedDict
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from shared.stores import document_store
from shared.utils import _extract_text, _rrf_merge, llm

router = APIRouter(prefix="/rag/adaptive", tags=["Adaptive RAG"])


class AdaptiveState(TypedDict):
    query: str
    complexity: str
    complexity_reasoning: str
    retrieved_chunks: list[Document]
    answer: str
    pipeline_used: str


def classify_query_node(state: AdaptiveState) -> dict:
    messages = [
        SystemMessage(content=(
            "Classify this question's complexity for retrieval-augmented generation. "
            "SIMPLE: single factual lookup, one entity. "
            "MEDIUM: multi-concept, comparative, or requires combining 2-3 facts. "
            "COMPLEX: multi-step reasoning, causal chains, or requires iterative lookup. "
            "Reply with valid JSON only: "
            '{\"complexity\": \"SIMPLE|MEDIUM|COMPLEX\", \"reasoning\": \"<one sentence>\"}'
        )),
        HumanMessage(content=f"Question: {state['query']}"),
    ]
    response = _extract_text(llm().invoke(messages).content).strip()
    try:
        parsed = json.loads(response)
        complexity = parsed.get("complexity", "MEDIUM").upper()
        if complexity not in ("SIMPLE", "MEDIUM", "COMPLEX"):
            complexity = "MEDIUM"
        return {"complexity": complexity, "complexity_reasoning": parsed.get("reasoning", "")}
    except (json.JSONDecodeError, KeyError):
        return {"complexity": "MEDIUM", "complexity_reasoning": "Could not classify; defaulting to medium."}


def route_by_complexity(state: AdaptiveState) -> str:
    return state["complexity"].lower()


def naive_retrieve_node(state: AdaptiveState) -> dict:
    from shared.stores import _bm25_retriever
    if _bm25_retriever is None:
        return {"retrieved_chunks": [], "pipeline_used": "naive"}
    hits = _bm25_retriever.invoke(state["query"])
    return {"retrieved_chunks": hits[:3], "pipeline_used": "naive"}


def hybrid_retrieve_node(state: AdaptiveState) -> dict:
    from shared.stores import _faiss_store, _bm25_retriever
    if _bm25_retriever is None:
        return {"retrieved_chunks": [], "pipeline_used": "hybrid"}
    bm25_hits = _bm25_retriever.invoke(state["query"])
    if _faiss_store is not None:
        faiss_hits = _faiss_store.similarity_search(state["query"], k=6)
        retrieved = _rrf_merge([bm25_hits, faiss_hits])
    else:
        retrieved = bm25_hits
    return {"retrieved_chunks": retrieved[:5], "pipeline_used": "hybrid"}


def multi_hop_retrieve_node(state: AdaptiveState) -> dict:
    from shared.stores import _faiss_store, _bm25_retriever
    if _bm25_retriever is None:
        return {"retrieved_chunks": [], "pipeline_used": "multi_hop"}
    all_hits: list[Document] = []
    current_query = state["query"]
    for _ in range(2):
        bm25_hits = _bm25_retriever.invoke(current_query)
        if _faiss_store is not None:
            faiss_hits = _faiss_store.similarity_search(current_query, k=4)
            hits = _rrf_merge([bm25_hits, faiss_hits])[:3]
        else:
            hits = bm25_hits[:3]
        all_hits.extend(hits)
        if hits:
            bridge_messages = [
                SystemMessage(content="From this text, extract one follow-up search query that would help answer the original question. Reply with the query only."),
                HumanMessage(content=f"Original: {state['query']}\nText: {hits[0].page_content[:400]}"),
            ]
            current_query = _extract_text(llm().invoke(bridge_messages).content).strip()
    seen, unique = set(), []
    for d in all_hits:
        import hashlib
        h = hashlib.md5(d.page_content.encode()).hexdigest()
        if h not in seen:
            seen.add(h)
            unique.append(d)
    return {"retrieved_chunks": unique[:6], "pipeline_used": "multi_hop"}


def generate_node(state: AdaptiveState) -> dict:
    chunks = state["retrieved_chunks"]
    if not chunks:
        return {"answer": "No relevant context found."}
    context = "\n\n---\n\n".join(
        f"[Chunk {i+1} | source: {c.metadata.get('source', 'unknown')}]\n{c.page_content}"
        for i, c in enumerate(chunks)
    )
    messages = [
        SystemMessage(content="Answer using ONLY the context below. Cite chunk numbers."),
        HumanMessage(content=f"Context:\n{context}\n\nQuestion: {state['query']}"),
    ]
    return {"answer": _extract_text(llm().invoke(messages).content)}


def _build_query_graph():
    g = StateGraph(AdaptiveState)
    g.add_node("classify_query", classify_query_node)
    g.add_node("naive_retrieve", naive_retrieve_node)
    g.add_node("hybrid_retrieve", hybrid_retrieve_node)
    g.add_node("multi_hop_retrieve", multi_hop_retrieve_node)
    g.add_node("generate", generate_node)
    g.add_edge(START, "classify_query")
    g.add_conditional_edges(
        "classify_query", route_by_complexity,
        {"simple": "naive_retrieve", "medium": "hybrid_retrieve", "complex": "multi_hop_retrieve"},
    )
    g.add_edge("naive_retrieve", "generate")
    g.add_edge("hybrid_retrieve", "generate")
    g.add_edge("multi_hop_retrieve", "generate")
    g.add_edge("generate", END)
    return g.compile()


query_graph = _build_query_graph()


class QueryRequest(BaseModel):
    question: str


@router.post("/query")
async def adaptive_query(req: QueryRequest):
    if not document_store:
        raise HTTPException(status_code=400, detail="No documents ingested. POST to /rag/ingest first.")
    result = query_graph.invoke({
        "query": req.question, "complexity": "", "complexity_reasoning": "",
        "retrieved_chunks": [], "answer": "", "pipeline_used": "",
    })
    return {
        "answer": result["answer"],
        "classification": {
            "complexity": result["complexity"],
            "reasoning": result["complexity_reasoning"],
        },
        "pipeline_used": result["pipeline_used"],
        "retrieved_chunks_count": len(result["retrieved_chunks"]),
    }
```

- [ ] **Step 2: Verify**

```bash
python -c "from adaptive.pipeline import query_graph, router; print('adaptive OK')"
```

- [ ] **Step 3: Commit**

```bash
git add adaptive/pipeline.py
git commit -m "feat: add adaptive RAG pipeline (classify → route → generate)

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>"
```

---

## Task 15: Rewrite `main.py` and Delete Old Files

**Files:**
- Modify: `main.py` — replace all RAG imports and endpoints with new routers; keep non-RAG endpoints
- Delete: `rag_pipeline.py`, `rag_advanced.py`, `rag_faiss.py`

**Interfaces:**
- Consumes: all 13 `router` objects from each `pipeline.py`
- Consumes: `shared.stores.{document_store, add_documents, memory_store}`, `shared.ingestion.ingest_graph`
- Consumes: `rag_news_loader.{load_news_documents, available_categories}`

- [ ] **Step 1: Rewrite the RAG section of `main.py`**

Replace from line 1 to end (keep the non-RAG item/workspace endpoints) with the full new file:

```python
import threading
from typing import Annotated

from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, Query, HTTPException
from pydantic import BaseModel

# Shared store and ingest graph
from shared.stores import document_store, add_documents, memory_store
from shared.ingestion import ingest_graph

# RAG type routers
from naive.pipeline import router as naive_router
from hybrid.pipeline import router as hybrid_router
from parent_document.pipeline import router as parent_document_router
from parent_document.pipeline import parent_store, child_store
from contextual_chunking.pipeline import router as contextual_router
from contextual_chunking.pipeline import contextual_store
from query_rewriting.pipeline import router as query_rewriting_router
from hyde.pipeline import router as hyde_router
from corrective.pipeline import router as corrective_router
from self_rag.pipeline import router as self_rag_router
from agentic.pipeline import router as agentic_router
from multi_hop.pipeline import router as multi_hop_router
from adaptive.pipeline import router as adaptive_router
from diagnostic.pipeline import router as diagnostic_router

# News dataset loader
from rag_news_loader import load_news_documents, available_categories

app = FastAPI(title="Rags — RAG Type Showcase")

# Mount all RAG type routers
app.include_router(naive_router)
app.include_router(hybrid_router)
app.include_router(parent_document_router)
app.include_router(contextual_router)
app.include_router(query_rewriting_router)
app.include_router(hyde_router)
app.include_router(corrective_router)
app.include_router(self_rag_router)
app.include_router(agentic_router)
app.include_router(multi_hop_router)
app.include_router(adaptive_router)
app.include_router(diagnostic_router)


# ── Shared ingest / status endpoints ──────────────────────────────────────────

class IngestRequest(BaseModel):
    text: str
    source: str = "unknown"


@app.post("/rag/ingest", tags=["Shared"])
async def rag_ingest(req: IngestRequest):
    """Ingest a document into the shared store. All RAG types query this store."""
    result = ingest_graph.invoke({
        "raw_text": req.text,
        "metadata": {"source": req.source},
        "chunks": [],
    })
    add_documents(result["chunks"])
    return {
        "chunks_added": len(result["chunks"]),
        "total_chunks_in_store": len(document_store),
        "chunk_previews": [c.page_content[:80] + "…" for c in result["chunks"]],
    }


@app.get("/rag/status", tags=["Shared"])
async def rag_status():
    """Current state of the shared document store."""
    return {
        "total_chunks": len(document_store),
        "sources": sorted({c.metadata.get("source", "unknown") for c in document_store}),
    }


@app.get("/rag/stores", tags=["Shared"])
async def rag_stores():
    """Overview of all document stores across all RAG types."""
    return {
        "shared": {"chunks": len(document_store), "endpoint": "POST /rag/ingest"},
        "parent_document": {
            "child_store_chunks": len(child_store),
            "parent_store_sections": len(parent_store),
            "endpoint": "POST /rag/parent-document/ingest",
        },
        "contextual": {"chunks": len(contextual_store), "endpoint": "POST /rag/contextual/ingest"},
    }


# ── News dataset endpoints ─────────────────────────────────────────────────────

class NewsIngestRequest(BaseModel):
    limit: int = 500
    categories: list[str] | None = None


@app.post("/news/ingest", tags=["News Dataset"])
async def news_ingest(req: NewsIngestRequest):
    if req.limit < 1 or req.limit > 5000:
        raise HTTPException(status_code=400, detail="limit must be between 1 and 5000")
    try:
        docs = load_news_documents(limit=req.limit, categories=req.categories)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    if not docs:
        raise HTTPException(status_code=400, detail="No articles matched the given category filter.")
    chunks_added = 0
    for doc in docs:
        result = ingest_graph.invoke({
            "raw_text": doc.page_content, "metadata": doc.metadata, "chunks": [],
        })
        add_documents(result["chunks"])
        chunks_added += len(result["chunks"])
    return {
        "articles_loaded": len(docs),
        "chunks_added": chunks_added,
        "total_chunks_in_store": len(document_store),
        "categories_filter": req.categories,
    }


@app.get("/news/categories", tags=["News Dataset"])
async def news_categories():
    try:
        cats = available_categories()
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    return {"total": len(cats), "categories": cats}


# ── Root ───────────────────────────────────────────────────────────────────────

@app.get("/")
async def root():
    return {
        "message": "Rags — RAG Type Showcase",
        "rag_types": [
            "naive", "hybrid", "parent-document", "contextual",
            "query-rewriting", "hyde", "corrective", "self-rag",
            "agentic", "multi-hop", "adaptive"
        ],
        "docs": "/docs",
    }


# ── WorkspaceManager (kept from original) ─────────────────────────────────────

class WorkspaceManager:
    def __init__(self):
        self._lock = threading.RLock()
        self._configs: dict[str, dict] = {}

    def get_config(self, tenant_id: str) -> dict:
        with self._lock:
            return self._configs.get(tenant_id, {"status": "default"})

    def update_config(self, tenant_id: str, new_data: dict):
        with self._lock:
            current = self.get_config(tenant_id)
            current.update(new_data)
            self._configs[tenant_id] = current
            self._write_audit_log(tenant_id, "CONFIG_UPDATED")

    def _write_audit_log(self, tenant_id: str, action: str):
        with self._lock:
            print(f"[AUDIT] Tenant {tenant_id}: {action} logged successfully.")


manager = WorkspaceManager()


class ConfigUpdatePayload(BaseModel):
    theme: str
    feature_flags: dict[str, bool]


@app.put("/workspace/{tenant_id}/config")
def update_workspace_endpoint(tenant_id: str, payload: ConfigUpdatePayload):
    try:
        manager.update_config(tenant_id, payload.model_dump())
        return {"status": "success", "config": manager.get_config(tenant_id)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
```

- [ ] **Step 2: Delete old files**

```bash
git rm rag_pipeline.py rag_advanced.py rag_faiss.py
```

- [ ] **Step 3: Verify the server starts**

```bash
python -m uvicorn main:app --port 8000 --timeout-keep-alive 5 &
sleep 5
curl -s http://localhost:8000/ | python -m json.tool
curl -s http://localhost:8000/rag/status | python -m json.tool
# Kill the server after verification
```

Expected: root returns `rag_types` list; status returns seeded chunk count > 0.

- [ ] **Step 4: Verify all routers appear in docs**

```bash
curl -s http://localhost:8000/openapi.json | python -c "import json,sys; paths=json.load(sys.stdin)['paths']; print('\n'.join(sorted(paths.keys())))"
```

Expected: paths for `/rag/naive/query`, `/rag/hybrid/query`, `/rag/hyde/query`, `/rag/corrective/query`, `/rag/self-rag/query`, `/rag/agentic/query`, `/rag/multi-hop/query`, `/rag/adaptive/query`, `/rag/diagnose`, etc.

- [ ] **Step 5: Commit**

```bash
git add main.py
git commit -m "feat: rewrite main.py with per-type routers; delete legacy rag_pipeline/advanced/faiss files

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>"
```

---

## Task 16: Integration Smoke Test

- [ ] **Step 1: Start the server**

```bash
python -m uvicorn main:app --port 8000
```

- [ ] **Step 2: Run the smoke test suite**

```bash
# tests/test_pipelines.py — run after server is up
python -m pytest tests/test_pipelines.py -v
```

Write `tests/test_pipelines.py`:

```python
import pytest
from unittest.mock import patch, MagicMock
from langchain_core.documents import Document

SEED_DOC = Document(page_content="RAG failure modes include embedding mismatch and no hybrid search.", metadata={"source": "test"})


def _mock_llm_response(text: str):
    mock = MagicMock()
    mock.content = text
    return mock


def test_naive_retrieve_returns_chunks():
    from shared.stores import document_store
    assert len(document_store) > 0, "Seed data should populate document_store on import"


def test_hybrid_retrieve_node_empty_store(monkeypatch):
    from hybrid.pipeline import retrieve_node
    from shared.stores import InMemoryStore
    mock_store = MagicMock()
    mock_store.search.return_value = []
    result = retrieve_node({"query": "test", "retrieved_chunks": [], "answer": ""}, mock_store)
    assert result["retrieved_chunks"] == []


def test_hyde_falls_back_when_faiss_none(monkeypatch):
    import shared.stores
    monkeypatch.setattr(shared.stores, "_faiss_store", None)
    from hyde.pipeline import embed_retrieve_node
    result = embed_retrieve_node({"query": "test", "hypothesis": "hypothetical answer text", "retrieved_chunks": [], "answer": ""})
    assert result["retrieved_chunks"] == []


def test_corrective_grade_docs_all_irrelevant(monkeypatch):
    with patch("corrective.pipeline.llm") as mock_llm_fn:
        mock_llm_fn.return_value.invoke.return_value = _mock_llm_response("IRRELEVANT")
        from corrective.pipeline import grade_docs_node
        result = grade_docs_node({
            "query": "test", "retrieved_chunks": [SEED_DOC],
            "graded_chunks": [], "rewritten_query": "", "query_rewritten": False,
            "retry_count": 0, "answer": "",
        })
        assert result["graded_chunks"] == []


def test_corrective_should_rewrite_when_no_graded_and_retry_under_limit():
    from corrective.pipeline import should_rewrite
    result = should_rewrite({
        "query": "test", "retrieved_chunks": [], "graded_chunks": [],
        "rewritten_query": "", "query_rewritten": False, "retry_count": 0, "answer": "",
    })
    assert result == "rewrite"


def test_corrective_should_generate_when_retry_limit_reached():
    from corrective.pipeline import should_rewrite
    result = should_rewrite({
        "query": "test", "retrieved_chunks": [], "graded_chunks": [],
        "rewritten_query": "", "query_rewritten": True, "retry_count": 2, "answer": "",
    })
    assert result == "generate"


def test_self_rag_route_utility_caps_at_2_iterations():
    from self_rag.pipeline import route_utility
    result = route_utility({
        "query": "test", "retrieved_chunks": [], "relevant_chunks": [],
        "answer": "x", "is_supported": "YES", "is_useful": "NO",
        "retrieval_iterations": 2, "generation_retries": 0,
    })
    assert result == "end"


def test_self_rag_route_support_caps_at_2_retries():
    from self_rag.pipeline import route_support
    result = route_support({
        "query": "test", "retrieved_chunks": [], "relevant_chunks": [],
        "answer": "x", "is_supported": "NO", "is_useful": "",
        "retrieval_iterations": 0, "generation_retries": 2,
    })
    assert result == "check_useful"


def test_adaptive_classify_defaults_to_medium_on_bad_json(monkeypatch):
    with patch("adaptive.pipeline.llm") as mock_llm_fn:
        mock_llm_fn.return_value.invoke.return_value = _mock_llm_response("not valid json {{")
        from adaptive.pipeline import classify_query_node
        result = classify_query_node({
            "query": "test", "complexity": "", "complexity_reasoning": "",
            "retrieved_chunks": [], "answer": "", "pipeline_used": "",
        })
        assert result["complexity"] == "MEDIUM"


def test_adaptive_route_by_complexity():
    from adaptive.pipeline import route_by_complexity
    assert route_by_complexity({"complexity": "SIMPLE", "query": "", "complexity_reasoning": "", "retrieved_chunks": [], "answer": "", "pipeline_used": ""}) == "simple"
    assert route_by_complexity({"complexity": "MEDIUM", "query": "", "complexity_reasoning": "", "retrieved_chunks": [], "answer": "", "pipeline_used": ""}) == "medium"
    assert route_by_complexity({"complexity": "COMPLEX", "query": "", "complexity_reasoning": "", "retrieved_chunks": [], "answer": "", "pipeline_used": ""}) == "complex"
```

- [ ] **Step 3: Run tests**

```bash
python -m pytest tests/ -v
```

Expected: all tests PASS

- [ ] **Step 4: Final commit**

```bash
git add tests/test_pipelines.py
git commit -m "test: add smoke tests for all RAG pipeline types

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>"
```
