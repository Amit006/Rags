# RAG Restructure Design — All Types, Folder-per-Type

**Date:** 2026-11-30  
**Scope:** Restructure the Rags project so every RAG type lives in its own folder under a `rag/` package. Migrate existing code, implement 6 new RAG types, rewire `main.py`.

---

## 1. Goals

- One folder per RAG type inside `c:\Users\nayek\Documents\Work\Rags\rag\`
- A `shared/` folder for code imported by multiple types
- All 13 RAG types exposed as FastAPI endpoints in `main.py` (which stays at the project root)
- Existing files (`rag_pipeline.py`, `rag_advanced.py`, `rag_faiss.py`) deleted after migration

---

## 2. Final Folder Structure

```
Rags/
  rag/
    __init__.py
    shared/
      __init__.py
      embeddings.py          # HuggingFaceEmbeddings singleton (all-MiniLM-L6-v2)
      stores.py              # global document_store, InMemoryStore, FAISS, BM25
      utils.py               # _extract_text, _rrf_merge, _dedup, _content_hash, llm()
    naive/
      __init__.py
      pipeline.py            # BM25-only: chunk → retrieve → generate
    hybrid/
      __init__.py
      pipeline.py            # BM25 + FAISS + RRF (from rag_pipeline.py)
    parent_document/
      __init__.py
      pipeline.py            # 128-tok child index → 1024-tok parent return
    contextual_chunking/
      __init__.py
      pipeline.py            # Claude-generated 1-sentence context prefix per chunk
    query_rewriting/
      __init__.py
      pipeline.py            # 3-variant query expansion + multi-BM25 merge
    hyde/
      __init__.py
      pipeline.py            # Hypothetical Document Embeddings (NEW)
    corrective/
      __init__.py
      pipeline.py            # CRAG — grade docs, re-retrieve if below threshold (NEW)
    self_rag/
      __init__.py
      pipeline.py            # Decide to retrieve, reflect on relevance + grounding (NEW)
    agentic/
      __init__.py
      pipeline.py            # LangGraph ReAct agent with search tool (NEW)
    multi_hop/
      __init__.py
      pipeline.py            # Iterative retrieval — each hop seeds next query (NEW)
    adaptive/
      __init__.py
      pipeline.py            # Classify query complexity → route to pipeline (NEW)
    diagnostic/
      __init__.py
      pipeline.py            # Failure tracing: retrieval + grounding verdicts
  main.py                    # FastAPI, APIRouter per type (stays at root)
  rag_news_loader.py         # Unchanged
  docs/
    superpowers/specs/       # This file lives here
```

---

## 3. Shared Module (`rag/shared/`)

### `embeddings.py`
Single `HuggingFaceEmbeddings` instance (`all-MiniLM-L6-v2`, 384-dim).  
Downloaded once to `~/.cache/huggingface/`, reused by hybrid, HyDE, and all types that need dense search.

### `stores.py`
Global shared state all types read from:
- `memory_store: InMemoryStore` — LangGraph canonical store (MD5-keyed, deduplicates)
- `document_store: list[Document]` — backward-compat mirror list
- `_faiss_store: FAISS | None` — dense index, None until first ingest
- `_bm25_retriever: BM25Retriever | None` — rebuilt on every `add_documents()` call
- `add_documents(docs)` — writes to all three, rebuilds indexes
- Pre-seeds with the RAG failure modes reference text on import

### `utils.py`
- `_extract_text(content) -> str` — handles str or list-of-blocks Claude response
- `_rrf_merge(ranked_lists, k=60) -> list[Document]` — Reciprocal Rank Fusion
- `_dedup(docs) -> list[Document]` — content-hash deduplication
- `_content_hash(doc) -> str` — MD5 of page_content
- `llm() -> ChatAnthropic` — returns `claude-haiku-5-5` instance (Haiku for all types)
- `chunk_text(raw_text, metadata, size=500, overlap=50) -> list[Document]` — shared splitter

---

## 4. RAG Types

### 4.1 Naive (`rag/naive/`)
**Concept:** The simplest possible RAG — BM25 keyword retrieval only, no dense embeddings.

**LangGraph:** `START → chunk → retrieve(BM25) → generate → END`

**Endpoints:**  
`POST /rag/naive/query` — queries `document_store` with BM25, generates with Claude Haiku

---

### 4.2 Hybrid (`rag/hybrid/`)
**Concept:** Fuse BM25 sparse and FAISS dense retrieval via Reciprocal Rank Fusion.  
Migrated from `rag_pipeline.py`.

**LangGraph:**  
- `ingest_graph`: `START → chunk → END`  
- `query_graph`: `START → retrieve(BM25+FAISS+RRF) → generate → END`

**Endpoints:**  
`POST /rag/hybrid/ingest`  
`POST /rag/hybrid/query`

---

### 4.3 Parent Document (`rag/parent_document/`)
**Concept:** Index small (128-tok) child chunks for precision; return large (1024-tok) parent sections to the LLM for context richness.  
Migrated from `rag_advanced.py` Technique A.

**Own stores:** `parent_store: dict[str, Document]`, `child_store: list[Document]`

**Endpoints:**  
`POST /rag/parent-document/ingest`  
`POST /rag/parent-document/query`

---

### 4.4 Contextual Chunking (`rag/contextual_chunking/`)
**Concept:** Use Claude Haiku to prepend a 1-sentence context summary to each chunk before indexing (Anthropic contextual retrieval).  
Migrated from `rag_advanced.py` Technique B.

**Own store:** `contextual_store: list[Document]`

**Endpoints:**  
`POST /rag/contextual/ingest` (1 Haiku call per chunk)  
`POST /rag/contextual/query`

---

### 4.5 Query Rewriting (`rag/query_rewriting/`)
**Concept:** Claude Haiku rewrites the user query into 3 variants (acronyms, synonyms, sub-questions). BM25 runs on each; results merge and deduplicate.  
Migrated from `rag_advanced.py` Technique C.

**Endpoint:**  
`POST /rag/query-rewriting/query`

---

### 4.6 HyDE (`rag/hyde/`)
**Concept:** Instead of embedding the raw query, ask Claude to generate a *hypothetical* answer to the question, then embed that hypothetical answer and use it for FAISS retrieval. Hypothetical answers are closer in embedding space to real document chunks than raw questions.

**LangGraph:** `START → generate_hypothesis → embed_and_retrieve(FAISS) → generate → END`

Nodes:
- `generate_hypothesis_node` — Claude Haiku writes a ~100-word fake answer
- `embed_retrieve_node` — embeds the hypothesis, calls `_faiss_store.similarity_search(hypothesis_text, k=5)`
- `generate_node` — standard Claude generation over retrieved chunks

**Endpoint:**  
`POST /rag/hyde/query`

---

### 4.7 Corrective RAG (`rag/corrective/`)
**Concept:** After retrieval, grade each chunk for relevance (Claude Haiku). If all chunks are irrelevant, reformulate the query and retrieve again (up to 2 retries). Only generate once a relevance threshold is met or retries are exhausted.

**LangGraph:**
```
START → retrieve → grade_docs
      → (all_relevant)  → generate → END
      → (some_relevant) → generate → END
      → (none_relevant) → rewrite_query → retrieve → grade_docs → generate → END
```

Nodes:
- `retrieve_node` — hybrid BM25+FAISS from shared store
- `grade_docs_node` — Claude Haiku rates each chunk RELEVANT / IRRELEVANT
- `rewrite_query_node` — Claude Haiku produces a reformulated query
- `generate_node` — generates only from RELEVANT-graded chunks

**Endpoint:**  
`POST /rag/corrective/query`

Response includes: `answer`, `relevance_grades`, `query_rewritten: bool`, `rewritten_query`

---

### 4.8 Self-RAG (`rag/self_rag/`)
**Concept:** The LLM uses special reflection tokens to decide:
1. **IsREL** — is the retrieved chunk relevant to the query?
2. **IsSUP** — is the generated answer supported by the chunk?
3. **IsUSE** — is the final answer useful/complete?

If IsREL=No → skip that chunk. If IsSUP=No → retry generation. If IsUSE=No → trigger retrieval again.

**LangGraph:**
```
START → retrieve → filter_relevant(IsREL) → generate
      → check_support(IsSUP)
        → (supported) → check_useful(IsUSE)
          → (useful)    → END
          → (not useful) → retrieve (loop, max 2)
        → (not supported) → generate (retry, max 2)
```

Nodes: `retrieve_node`, `reflect_relevance_node`, `generate_node`, `reflect_support_node`, `reflect_utility_node`

**Endpoint:**  
`POST /rag/self-rag/query`

Response includes: `answer`, `reflection_tokens: {is_rel, is_sup, is_use}`, `retrieval_iterations`

---

### 4.9 Agentic RAG (`rag/agentic/`)
**Concept:** A LangGraph ReAct agent that has a `search_documents` tool. The agent decides when to search and what to search for, can search multiple times with different queries, and synthesizes findings into a final answer.

**LangGraph:** `create_react_agent(llm, tools=[search_documents_tool])`

Tools:
- `search_documents(query: str) -> str` — hybrid BM25+FAISS over shared store, returns formatted chunk text

The agent loop runs until the LLM produces a final answer (no more tool calls). Max iterations: 5.

**Endpoint:**  
`POST /rag/agentic/query`

Response includes: `answer`, `tool_calls: list[{query, chunks_found}]`, `iterations`

---

### 4.10 Multi-hop RAG (`rag/multi_hop/`)
**Concept:** For complex questions requiring chained reasoning. Each hop retrieves context, the LLM extracts a sub-answer or bridge entity, and that entity seeds the next retrieval. Continues until the LLM determines the question is fully answered or max hops (3) are reached.

**LangGraph:**
```
START → retrieve_hop → extract_bridge → (done?) → generate → END
                    ↑__________________________|  (loop)
```

Nodes:
- `retrieve_hop_node` — BM25+FAISS over current query
- `extract_bridge_node` — Claude Haiku: "What intermediate fact did you learn? What should we look up next?"
- `should_continue_node` — conditional: continue loop or proceed to generate
- `generate_node` — final generation with all accumulated context

State carries: `hops: list[{query, chunks, bridge}]`, `hop_count`, `accumulated_context`

**Endpoint:**  
`POST /rag/multi-hop/query`

Response includes: `answer`, `hops: [{query, bridge_entity, chunks_found}]`, `total_hops`

---

### 4.11 Adaptive RAG (`rag/adaptive/`)
**Concept:** Classify the incoming query's complexity first, then route it to the appropriate pipeline:
- **Simple** (factual, one entity) → Naive RAG
- **Medium** (multi-concept, comparative) → Hybrid RAG
- **Complex** (multi-step, reasoning chain) → Multi-hop RAG

**LangGraph:**
```
START → classify_query
      → (simple)  → naive_retrieve  → generate → END
      → (medium)  → hybrid_retrieve → generate → END
      → (complex) → multi_hop_retrieve → generate → END
```

Nodes:
- `classify_query_node` — Claude Haiku: classify as SIMPLE / MEDIUM / COMPLEX + reasoning
- Then delegates to the appropriate retrieval subgraph

**Endpoint:**  
`POST /rag/adaptive/query`

Response includes: `answer`, `classification: {complexity, reasoning}`, `pipeline_used`

---

### 4.12 Diagnostic (`rag/diagnostic/`)
**Concept:** Trace a bad answer backward through the pipeline to identify the failure stage.  
Migrated from `rag_advanced.py` Diagnostic Protocol.

**LangGraph:** `START → retrieve → generate → check_retrieval → check_grounding → diagnose → END`

**Endpoint:**  
`POST /rag/diagnose`

---

## 5. `main.py` Structure

```python
from fastapi import FastAPI
from rag.hybrid.pipeline   import router as hybrid_router
from rag.naive.pipeline    import router as naive_router
# ... one import per type
# Each pipeline.py exposes: router = APIRouter(prefix="/rag/<type>", tags=["<Type> RAG"])

app = FastAPI()
app.include_router(hybrid_router)
app.include_router(naive_router)
# ...
```

Top-level shared endpoints remain directly in `main.py`:
- `POST /rag/ingest` — ingest into shared store
- `GET  /rag/status` — shared store overview
- `GET  /rag/stores` — all stores overview
- `POST /news/ingest`, `GET /news/categories`

---

## 6. Migration Plan

**Files to migrate (then delete):**
| Old file | New location |
|---|---|
| `rag_pipeline.py` | split into `rag/shared/stores.py` + `rag/hybrid/pipeline.py` |
| `rag_advanced.py` | split into `rag/parent_document/`, `rag/contextual_chunking/`, `rag/query_rewriting/`, `rag/diagnostic/` |
| `rag_faiss.py` | `rag/naive/pipeline.py` (upgraded to FastAPI router) |

**Files to keep unchanged:**
- `rag_news_loader.py`
- `main.py` (heavily edited, but same file)
- `test.py`
- `.env`, `.gitignore`, `pyproject.toml`

---

## 7. Implementation Order

1. Create `rag/` package skeleton (all folders + `__init__.py` files)
2. Write `rag/shared/` (embeddings, stores, utils) — foundation for everything
3. Migrate `hybrid/` (most complex existing code, proves shared store works)
4. Migrate `naive/`, `parent_document/`, `contextual_chunking/`, `query_rewriting/`, `diagnostic/`
5. Implement new types: `hyde/`, `corrective/`, `self_rag/`, `agentic/`, `multi_hop/`, `adaptive/`
6. Rewrite `main.py` to import all routers
7. Delete old `rag_pipeline.py`, `rag_advanced.py`, `rag_faiss.py`
8. Test all endpoints, commit

---

## 8. Constraints

- LLM: `claude-haiku-5-5` for all types (fast, cheap, consistent)
- Embeddings: `all-MiniLM-L6-v2` (384-dim, cached after first download)
- No external web search tools (CRAG reformulates instead of searching the web)
- Max retries / hops: 2–3 (guards against infinite loops in Self-RAG, Multi-hop)
- All new types query the shared `document_store` (ingest once via `POST /rag/ingest`)
