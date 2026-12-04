# RAG Interview Questions — Rags Repo

Questions drawn directly from the implementations in this repository. Each section links back to a specific file or design decision.

---

## 1. RAG Fundamentals

**Q: What are the four stages of a RAG pipeline and what failure modes exist at each?**

> Stage 1 — Ingestion: bad PDF parsing, duplicates. Stage 2 — Chunking: answers split across chunks, no metadata. Stage 3 — Retrieval: embedding mismatch, no hybrid search, no re-ranker, top-K miscalibration. Stage 4 — Generation: LLM ignores context, conflicting chunks. (`shared/stores.py` seeds the full reference text.)

---

**Q: Why does this project seed the document store at startup instead of requiring a manual ingest call?**

> `_seed_document_store()` in `shared/stores.py` loads the RAG Failure Modes reference on import so every pipeline can answer questions immediately without user setup. It makes the demo zero-friction.

---

**Q: What is the difference between a dense retriever and a sparse retriever? When does each fail?**

> Dense (FAISS): embeds text into vectors and finds nearest neighbours by cosine similarity — good for semantic meaning, fails on exact keyword/ID lookups. Sparse (BM25): term-frequency ranking — good for exact matches, fails on paraphrases and synonyms.

---

**Q: What is Reciprocal Rank Fusion (RRF) and why is it used in the hybrid pipeline?**

> RRF merges ranked lists from multiple retrievers by summing `1 / (k + rank)` for each document, where `k` is a smoothing constant (60 by default). It is used in `hybrid/pipeline.py` via `_rrf_merge` to combine BM25 and FAISS results without needing calibrated scores from each system.

---

## 2. Shared Infrastructure

**Q: What embedding model is used and why?**

> `all-MiniLM-L6-v2` from HuggingFace Sentence Transformers, loaded as a module-level singleton in `shared/embeddings.py`. It runs locally (no API key), is fast, and covers general semantic similarity well for a learning project.

---

**Q: What three stores are initialised in `shared/stores.py` and what does each do?**

> 1. `_faiss_store` — FAISS index for dense vector similarity search.
> 2. `_bm25_retriever` — BM25Retriever rebuilt from `document_store` on each `add_documents` call.
> 3. `memory_store` — LangGraph `InMemoryStore` keyed by MD5 hash of chunk content, used by nodes that need LangGraph's store injection API.

---

**Q: Why is `_bm25_retriever` rebuilt from scratch on every `add_documents` call?**

> BM25 requires the full corpus to calculate IDF (inverse document frequency). There is no incremental update — the retriever must be re-created with the full `document_store` list every time new documents are added.

---

**Q: What is `get_reranked_retriever` and how does it work?**

> It wraps any retriever with a `ContextualCompressionRetriever` backed by `CrossEncoderReranker` using `BAAI/bge-reranker-base`. The base retriever fetches a wide candidate set; the cross-encoder scores each candidate against the query and returns the top-N highest-scoring ones. The model loads lazily on first call and is shared across all callers.

---

**Q: What is the difference between a bi-encoder (embedding model) and a cross-encoder (re-ranker)?**

> A bi-encoder encodes the query and each document independently into vectors — fast but loses interaction between query and document tokens. A cross-encoder receives the query and document concatenated — slower (O(n) LLM calls) but far more accurate because it attends to both simultaneously.

---

## 3. Naive RAG (`naive/pipeline.py`)

**Q: Describe the Naive RAG pipeline graph.**

> Two nodes: `retrieve` (BM25, k=5) → `generate` (Claude Sonnet with citation-enforcing system prompt). No embedding, no feedback loop.

---

**Q: What failure modes does Naive RAG leave unaddressed?**

> No dense retrieval (misses semantic matches), no hybrid fusion, no re-ranking, no query expansion, no self-correction. It only addresses Stage 2 chunking and Stage 4 citation.

---

## 4. Hybrid RAG (`hybrid/pipeline.py`)

**Q: How does the hybrid pipeline fall back gracefully when FAISS is not yet populated?**

> In `retrieve_node`, if `_faiss_store is None`, it returns BM25 results directly without attempting FAISS lookup. This handles the state before any documents have been embedded.

---

**Q: Why does the hybrid pipeline pass `store=memory_store` to `g.compile()` but Naive RAG does not?**

> Hybrid's `retrieve_node` takes a `store: BaseStore` parameter, which LangGraph injects at runtime — it uses the store to check whether any documents exist before hitting BM25/FAISS. Naive RAG checks `document_store` (a plain Python list) directly instead.

---

## 5. HyDE (`hyde/pipeline.py`)

**Q: Explain HyDE — Hypothetical Document Embeddings.**

> HyDE generates a hypothetical passage that *would* answer the question (using the LLM), then embeds that passage and uses it as the query vector against FAISS. The idea is that a hypothetical answer is semantically closer to real answer chunks than the raw question is.

---

**Q: What is the graph shape in HyDE and how does it differ from Naive RAG?**

> `generate_hypothesis` → `retrieve` → `generate` — three nodes instead of two. The first node uses the LLM to produce the hypothesis; retrieval then queries FAISS with the hypothesis text; the final node generates the answer from the retrieved chunks.

---

**Q: What happens in HyDE if FAISS is empty?**

> `retrieve_node` checks `if _faiss_store is None` and returns an empty chunk list. The `generate_node` downstream returns "No relevant context found." HyDE requires FAISS; it cannot fall back to BM25 because BM25 uses term frequency, not semantic vectors.

---

## 6. Corrective RAG (`corrective/pipeline.py`)

**Q: Describe the CRAG loop. What is the stopping condition?**

> `retrieve` → `grade` (each chunk labelled RELEVANT/IRRELEVANT) → conditional: if grade is IRRELEVANT and `corrections < _MAX_CORRECTIONS` (2), go to `rewrite`; else go to `generate`. `rewrite` rewrites the query and loops back to `retrieve`. The loop stops either when relevant chunks are found or the correction budget is exhausted.

---

**Q: Why does CRAG use a per-chunk grading approach rather than grading the whole retrieved set?**

> Per-chunk grading allows CRAG to keep the relevant chunks and discard only the irrelevant ones, rather than discarding the entire retrieval. This reduces information loss when only some chunks are off-target.

---

**Q: What does the `should_correct` router function return and what are its conditions?**

> `Literal["rewrite", "generate"]`. Returns `"rewrite"` only if `grade == "IRRELEVANT"` AND `corrections < _MAX_CORRECTIONS`; otherwise returns `"generate"`. The corrections cap prevents infinite loops.

---

## 7. Self-RAG (`self_rag/pipeline.py`)

**Q: What are the three reflection stages in Self-RAG and what does each check?**

> 1. `reflect_relevance` — are the retrieved chunks relevant to the question? (YES/NO)
> 2. `reflect_support` — is the generated answer fully supported by the context, with no fabricated facts? (YES/NO)
> 3. `reflect_usefulness` — does the answer fully and directly address the question? (YES/NO)

---

**Q: How does Self-RAG differ from CRAG?**

> CRAG corrects *before* generation (grading retrieval quality and rewriting the query). Self-RAG corrects *during and after* generation — it checks whether the answer is grounded in the context and whether it is useful, potentially regenerating if unsupported.

---

**Q: What is the retry mechanism in Self-RAG?**

> `SelfRAGState` carries a `retries` counter. If `is_relevant` is False and `retries < _MAX_RETRIES` (2), the graph loops back to `retrieve` via `increment_retry`. If `is_supported` is False and `retries < _MAX_RETRIES`, it loops back to `generate`. The cap prevents infinite loops.

---

## 8. Agentic RAG (`agentic/pipeline.py`)

**Q: How is Agentic RAG architecturally different from the other 11 pipelines?**

> It uses `create_react_agent` (LangGraph's prebuilt ReAct loop) instead of a custom `StateGraph`. The LLM decides autonomously when and how many times to call `search_documents`, rather than following a fixed graph sequence.

---

**Q: What is a ReAct agent loop?**

> Reason + Act: the LLM reasons about what to do, calls a tool (action), observes the result, reasons again, and repeats until it decides to produce a final answer. It is a think-act-observe loop.

---

**Q: What is the `search_documents` tool and why is it decorated with `@tool`?**

> It is a plain Python function wrapped with LangChain's `@tool` decorator, which extracts the function name and docstring to register it as a callable tool for the LLM. The LLM can call it with a `query` string to search BM25 over `document_store`.

---

**Q: Why does Agentic RAG rebuild `_build_agent()` on every request instead of compiling it once?**

> `llm()` returns a new `ChatAnthropic` instance on each call. Rebuilding the agent ensures a clean state per request and avoids sharing mutable LLM state across concurrent requests.

---

## 9. Multi-Hop RAG (`multi_hop/pipeline.py`)

**Q: What problem does Multi-Hop RAG solve that single-pass retrieval cannot?**

> Questions that require chaining facts — e.g., "What technique was used by the system that achieved state-of-the-art on X?" — need multiple retrievals. The first hop fetches context about X; the bridge entity extractor identifies the system name; the second hop fetches details about that system.

---

**Q: What is a bridge entity and how is it extracted?**

> A bridge entity is an intermediate concept/term needed to continue reasoning. After each retrieval, the LLM inspects the accumulated context and outputs the next entity to look up, or `DONE` if the context is sufficient. The extraction is in `extract_bridge_node`.

---

**Q: What is the loop exit condition in Multi-Hop RAG?**

> `should_continue_hopping` returns `"generate"` if `bridge_entity.upper() == "DONE"` or `hops_done >= _MAX_HOPS` (3). Otherwise it returns `"retrieve"` to continue.

---

## 10. Adaptive RAG (`adaptive/pipeline.py`)

**Q: How does Adaptive RAG decide which retrieval path to take?**

> `classify_node` sends the question to the LLM with a prompt that returns `SIMPLE`, `MEDIUM`, or `COMPLEX`. The `route_by_complexity` conditional edge maps each label to a different retrieve node.

---

**Q: What is different about the COMPLEX retrieval path?**

> `complex_retrieve_node` first asks the LLM to decompose the question into 2 sub-queries, then retrieves for each sub-query plus the original query (3 queries total), deduplicates the results, and returns up to 8 chunks. It is the only path that uses query decomposition.

---

**Q: What is the difference in `k` values across the three retrieve nodes?**

> SIMPLE: k=2 (single fact needed). MEDIUM: k=5 (a few related pieces). COMPLEX: k=4 per sub-query (3 queries × 4 chunks, deduped to 8 max).

---

## 11. Contextual Chunking (`contextual_chunking/pipeline.py`)

**Q: What failure mode does contextual chunking address?**

> Chunks without provenance — a chunk that says "this method reduced error by 15%" is meaningless without knowing which paper, which method, which task. Contextual chunking prefixes each chunk with an LLM-generated summary of the document context (title, section, theme) so the chunk is self-contained.

---

## 12. Query Rewriting (`query_rewriting/pipeline.py`)

**Q: Why generate multiple queries instead of just one?**

> A single query may miss relevant documents due to vocabulary mismatch (the user says "fast" but the document says "efficient"). Multi-query expansion generates semantically varied phrasings, runs all of them, and merges the results to improve recall.

---

## 13. Diagnostic RAG (`diagnostic/pipeline.py`)

**Q: What does the Diagnostic pipeline expose that the others do not?**

> It grades every retrieved chunk individually and returns the grades alongside the answer, so callers can see which chunks were considered relevant. This is useful for debugging and evaluating retrieval quality in development.

---

## 14. LangGraph

**Q: What is a `StateGraph` in LangGraph?**

> A directed graph where nodes are Python functions that receive a typed state dict and return a partial update dict. LangGraph merges the update into the state and passes it to the next node. `TypedDict` defines the state schema.

---

**Q: What is the difference between `add_edge` and `add_conditional_edges`?**

> `add_edge(A, B)` — always go from A to B. `add_conditional_edges(A, fn, mapping)` — call `fn(state)` after A; its return value is looked up in `mapping` to decide the next node. Used in CRAG, Self-RAG, Adaptive, and Multi-Hop for branching logic.

---

**Q: Why do some pipelines call `g.compile(store=memory_store)` and others just `g.compile()`?**

> Nodes that declare a `store: BaseStore` parameter receive LangGraph's store via dependency injection — this only works when the graph is compiled with a store. Pipelines that use the store for existence checks (e.g., Hybrid) pass it at compile time; pipelines that use the plain `document_store` list directly do not need it.

---

**Q: What is the purpose of `TypedDict` in state definitions like `QueryState`, `CRAGState`, `SelfRAGState`?**

> It provides a typed contract for LangGraph's state. Each node can read any key and return a partial dict with only the keys it updates. LangGraph merges updates shallowly — returning `{"answer": "..."}` leaves all other keys intact.

---

## 15. System Design

**Q: Why do all 12 pipelines share one document store rather than each having its own?**

> A shared store means ingesting a document once makes it available across all techniques. This lets you compare how different techniques answer the same query against the same corpus. Per-technique stores would require re-ingesting for every technique you want to test.

---

**Q: What would you change to make this production-ready?**

> Replace in-memory FAISS with a persistent vector DB (pgvector, Pinecone, Weaviate). Add document deduplication at ingest. Implement proper authentication on the API. Add observability (latency per node, retrieval quality scores). Make the LLM configurable per request. Persist BM25 corpus to disk. Add rate limiting. Run embedding generation async during ingest.

---

**Q: What is the "lost-in-the-middle" problem and how would you mitigate it?**

> LLMs attend better to context at the beginning and end of their window than in the middle. Mitigations: keep top-K small (use a re-ranker to cut from 50 to 5), sort retrieved chunks by relevance score descending before passing to the prompt, or use a "long context re-ordering" step that moves the most relevant chunks to the ends.

---

**Q: Why is `temperature=0` used in generate nodes?**

> RAG generation should be deterministic and grounded — creativity increases the risk of hallucination by mixing retrieved facts with LLM priors. Temperature 0 makes the model pick the highest-probability token at each step, reducing fabrication.

---

**Q: How would you evaluate which of the 12 RAG techniques performs best on a given corpus?**

> Build an evaluation set of (question, gold answer) pairs. Run all 12 techniques. Score with: faithfulness (is the answer supported by retrieved context?), answer relevance (does the answer address the question?), context recall (do retrieved chunks contain the gold answer?), and context precision (what fraction of retrieved chunks are relevant?). Tools: RAGAS, TruLens, or a custom LLM-as-judge.

---

## 16. Python / API

**Q: Why does each pipeline define its own `QueryRequest` Pydantic model instead of sharing one?**

> Some pipelines return technique-specific fields (e.g., HyDE returns `hypothesis_used`, CRAG returns `corrections_made`, Adaptive returns `complexity_detected`). Keeping the response schemas separate allows each pipeline to evolve its interface independently.

---

**Q: What does `_extract_text` do and why is it needed?**

> It handles the case where `llm().invoke(messages).content` returns a list of content blocks (Anthropic's API can return structured content) rather than a plain string. `_extract_text` normalises both cases to a plain string.

---

**Q: Why is the `llm()` function a factory (returns a new instance each call) rather than a module-level singleton like `embeddings`?**

> `ChatAnthropic` holds conversation state internally in some configurations. A factory ensures each pipeline node gets a clean instance with no residual state from a previous invocation, which matters in a concurrent API server.
