# Rags — Multi-RAG API

FastAPI + LangChain + LangGraph + Anthropic Claude.

12 RAG techniques, each mounted as its own router, sharing a common document store and embedding layer.

---

## Architecture

```
POST /rag/{technique}/ingest   →  shared ingest_graph (LangGraph)
POST /rag/{technique}/query    →  per-technique query_graph (LangGraph)
GET  /rag/{technique}/status   →  document store state
```

### Shared infrastructure (`shared/`)

| Module | Role |
|--------|------|
| `shared/embeddings.py` | HuggingFace `all-MiniLM-L6-v2` singleton |
| `shared/stores.py` | Global FAISS + BM25 + LangGraph InMemoryStore; `get_reranked_retriever()` |
| `shared/ingestion.py` | LangGraph ingest graph — chunk → store |
| `shared/utils.py` | `llm()` → Claude Sonnet 5.5; `chunk_text()` |

### 12 RAG techniques

| Route prefix | Technique | Key idea |
|---|---|---|
| `/rag/naive` | Naive RAG | BM25-only baseline |
| `/rag/hybrid` | Hybrid RAG | BM25 + FAISS via RRF |
| `/rag/parent-document` | Parent Document | Search small chunks, return parent context |
| `/rag/contextual` | Contextual Chunking | LLM prefixes each chunk with document context |
| `/rag/query-rewriting` | Query Rewriting | Multi-query expansion for broader recall |
| `/rag/hyde` | HyDE | Generate hypothetical answer, embed it to retrieve |
| `/rag/corrective` | Corrective RAG (CRAG) | Self-correcting retrieval with grade + fallback |
| `/rag/self-rag` | Self-RAG | Three-stage reflection: relevance, support, usefulness |
| `/rag/agentic` | Agentic RAG | LangGraph ReAct agent with search tool |
| `/rag/multi-hop` | Multi-Hop RAG | Iterative bridge entity extraction |
| `/rag/adaptive` | Adaptive RAG | LLM classifies query complexity before retrieving |
| `/rag/diagnostic` | Diagnostic RAG | Grades chunks, filters below threshold |

---

## Quick Start

### Prerequisites

- Python 3.13+
- [uv](https://docs.astral.sh/uv/) package manager
- Anthropic API key — [console.anthropic.com](https://console.anthropic.com)

### Install & run

```bash
# 1. Install dependencies
uv sync

# 2. Set API key
$env:ANTHROPIC_API_KEY = "sk-ant-..."   # PowerShell
export ANTHROPIC_API_KEY="sk-ant-..."   # macOS / Linux

# 3. Start the server
uv run fastapi dev main.py
```

Server starts at `http://localhost:8000`. Interactive docs at `http://localhost:8000/docs`.

---

## Document Store

All 12 techniques share one document store seeded at startup with the RAG Failure Modes reference (~9 chunks). Queries work immediately without loading extra data.

To add richer content (arXiv abstracts + Wikipedia articles):

```bash
# In a second terminal while server is running
uv run python scripts/load_sample_data.py
```

After loading (~15 s) the store grows to ~60+ chunks.

### News dataset (optional)

```bash
pip install kaggle
# Place kaggle.json in ~/.kaggle/

kaggle datasets download -d rmisra/news-category-dataset --unzip -p data/

curl -X POST http://localhost:8000/rag/naive/ingest \
  -H "Content-Type: application/json" \
  -d '{"text": "<article text>", "source": "kaggle:news"}'
```

---

## API Reference

Every technique exposes the same three endpoints under its prefix.

### `GET /rag/{technique}/status`

```json
{ "total_chunks": 9, "sources": ["rag_failure_modes_reference"] }
```

### `POST /rag/{technique}/ingest`

```json
{ "text": "Your document text...", "source": "my-doc-v1" }
```

```json
{ "chunks_added": 4, "total_chunks_in_store": 13 }
```

### `POST /rag/{technique}/query`

```json
{ "question": "What is the lost-in-the-middle problem?" }
```

```json
{
  "answer": "...",
  "retrieved_chunks_count": 4,
  "retrieved_sources": [{ "chunk_preview": "...", "source": "..." }]
}
```

---

## Example Queries

```json
{ "question": "What causes answers to be split across chunks?" }
{ "question": "How does BM25 scoring work?" }
{ "question": "What is the lost-in-the-middle problem?" }
{ "question": "What failure modes exist in the ingestion stage?" }
{ "question": "How do cross-encoder re-rankers improve retrieval precision?" }
{ "question": "What is retrieval augmented generation?" }
{ "question": "How does a vector database store embeddings?" }
```

Try the same question across different techniques (e.g. `/rag/naive/query` vs `/rag/hyde/query`) to compare answers.

---

## Adding a Re-ranker to Any Pipeline

`shared/stores.py` exposes a plug-in re-ranker powered by `BAAI/bge-reranker-base` — runs locally, no API key needed:

```python
from shared.stores import get_reranked_retriever

# Wrap any retriever with a BGE cross-encoder second pass
compression_retriever = get_reranked_retriever(hybrid_retriever, top_n=5)
```

The cross-encoder model is loaded once on first call and shared across all callers.

---

## Project Structure

```
Rags/
├── main.py                        # FastAPI app — mounts all 12 RAG routers
├── shared/
│   ├── embeddings.py              # HuggingFace embeddings singleton
│   ├── stores.py                  # FAISS + BM25 + InMemoryStore + reranker
│   ├── ingestion.py               # LangGraph ingest graph
│   └── utils.py                   # llm() → Claude Sonnet 5.5, chunk_text()
├── naive/pipeline.py              # /rag/naive
├── hybrid/pipeline.py             # /rag/hybrid
├── parent_document/pipeline.py    # /rag/parent-document
├── contextual_chunking/pipeline.py# /rag/contextual
├── query_rewriting/pipeline.py    # /rag/query-rewriting
├── hyde/pipeline.py               # /rag/hyde
├── corrective/pipeline.py         # /rag/corrective
├── self_rag/pipeline.py           # /rag/self-rag
├── agentic/pipeline.py            # /rag/agentic
├── multi_hop/pipeline.py          # /rag/multi-hop
├── adaptive/pipeline.py           # /rag/adaptive
├── diagnostic/pipeline.py         # /rag/diagnostic
├── scripts/
│   └── load_sample_data.py        # Fetch arXiv + Wikipedia, POST to ingest
├── tests/
│   ├── test_shared.py             # Shared utilities unit tests
│   └── test_pipelines.py          # Smoke tests for all 12 pipelines
└── pyproject.toml
```

---

## Dependencies

| Package | Role |
|---------|------|
| `fastapi[standard]` | HTTP API framework |
| `langchain` | Document primitives, retrievers, compressors |
| `langchain-anthropic` | `ChatAnthropic` — Claude Sonnet 5.5 |
| `langchain-community` | `BM25Retriever`, `FAISS`, `CrossEncoderReranker`, `EnsembleRetriever` |
| `langchain-huggingface` | `HuggingFaceEmbeddings`, `HuggingFaceCrossEncoder` |
| `langchain-text-splitters` | `RecursiveCharacterTextSplitter` |
| `langgraph` | Pipeline state machine orchestration |
| `faiss-cpu` | Dense vector index |
| `rank-bm25` | BM25 sparse retrieval |
| `sentence-transformers` | Embedding + cross-encoder models (local) |
