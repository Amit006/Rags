from __future__ import annotations
import hashlib
from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_community.document_compressors.cross_encoder import CrossEncoderReranker
from langchain.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain_community.retrievers import EnsembleRetriever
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

No Re-ranker: Relying purely on embedding vector cosine distance prioritises semantic angle over exact precision. Add a cross-encoder re-ranker like BGE-Reranker as a second-stage filter on the top 50 chunks to narrow down to the top 5.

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

_cross_encoder: HuggingFaceCrossEncoder | None = None


def get_reranker(top_n: int = 5) -> CrossEncoderReranker:
    global _cross_encoder
    if _cross_encoder is None:
        _cross_encoder = HuggingFaceCrossEncoder(model_name="BAAI/bge-reranker-base")
    return CrossEncoderReranker(model=_cross_encoder, top_n=top_n)


def get_reranked_retriever(base_retriever, top_n: int = 5) -> ContextualCompressionRetriever:
    return ContextualCompressionRetriever(
        base_compressor=get_reranker(top_n=top_n),
        base_retriever=base_retriever,
    )
