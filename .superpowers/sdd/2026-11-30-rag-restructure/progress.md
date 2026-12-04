# SDD ledger — plan: docs/superpowers/plans/2026-11-30-rag-restructure.md

Ruling: Executing on master — all prior work is on master, user explicitly said "do it now" with no mention of branching. Cost if wrong: changes are on master directly with no isolation.

Pre-flight interface scan:
- Task 2 produces `shared.utils.llm`, Task 4+ consume it → consistent
- Task 3 produces `shared.stores.document_store` + `add_documents`, Tasks 4-16 consume them → consistent
- Task 3 produces `shared.ingestion.ingest_graph`, Task 15 consumes it → consistent
- Task 4 produces `hybrid.pipeline.router`, Task 15 consumes it → consistent (same pattern for all type tasks)
- Task 15 deletes rag_pipeline.py, rag_advanced.py, rag_faiss.py → no other tasks consume them, safe
Pre-flight: all shared interfaces consistent.
