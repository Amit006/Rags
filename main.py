import threading
from typing import Annotated

from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, Query, HTTPException
from pydantic import BaseModel

# ── Shared stores + ingestion ─────────────────────────────────────────────────
from shared.stores import document_store, add_documents
from shared.ingestion import ingest_graph

# ── RAG routers ───────────────────────────────────────────────────────────────
from naive.pipeline import router as naive_router
from hybrid.pipeline import router as hybrid_router
from parent_document.pipeline import router as parent_document_router
from contextual_chunking.pipeline import router as contextual_chunking_router
from query_rewriting.pipeline import router as query_rewriting_router
from hyde.pipeline import router as hyde_router
from corrective.pipeline import router as corrective_router
from self_rag.pipeline import router as self_rag_router
from agentic.pipeline import router as agentic_router
from multi_hop.pipeline import router as multi_hop_router
from adaptive.pipeline import router as adaptive_router
from diagnostic.pipeline import router as diagnostic_router

# ── News dataset loader ───────────────────────────────────────────────────────
from rag_news_loader import load_news_documents, available_categories


app = FastAPI(title="Rags — Multi-RAG API", version="2.0.0")

# Mount all RAG routers
app.include_router(naive_router)
app.include_router(hybrid_router)
app.include_router(parent_document_router)
app.include_router(contextual_chunking_router)
app.include_router(query_rewriting_router)
app.include_router(hyde_router)
app.include_router(corrective_router)
app.include_router(self_rag_router)
app.include_router(agentic_router)
app.include_router(multi_hop_router)
app.include_router(adaptive_router)
app.include_router(diagnostic_router)


# ── Health / examples ─────────────────────────────────────────────────────────

@app.get("/")
async def root():
    return {"message": "Rags Multi-RAG API v2 — see /docs for all endpoints."}


@app.get("/items/{item_id}")
async def read_item(item_id: str, q: str | None = None, short: bool = False):
    item: dict = {"item_id": item_id}
    if q:
        item["q"] = q
    if not short:
        item["description"] = "This is an amazing item that has a long description"
    item["short"] = short
    return item


@app.get("/users/{user_id}/items/{item_id}")
async def read_user_item(user_id: int, item_id: str, q: str | None = None, short: bool = False):
    item: dict = {"item_id": item_id, "owner_id": user_id}
    if q:
        item["q"] = q
    if not short:
        item["description"] = "This is an amazing item that has a long description"
    item["short"] = short
    return item


@app.get("/newItems/{item_id}")
async def new_item(item_id: str, needy: str):
    return {"item_id": item_id, "needy": needy}


@app.get("/multiItems/{item_id}")
async def multi_item(item_id: str, needy: str, skip: int = 0, limit: int | None = None):
    return {"item_id": item_id, "needy": needy, "skip": skip, "limit": limit}


class Item(BaseModel):
    name: str
    description: str | None = None
    price: float
    tax: float | None = None


@app.post("/items")
async def create_item(item: Item):
    item_dict = item.model_dump()
    if item.tax is not None:
        item_dict["price_with_tax"] = item.price + item.tax
    return item_dict


@app.put("/viewItems/{item_id}")
async def update_item(item_id: int, item: Item, q: str | None = None):
    result = {"item_id": item_id, **item.model_dump()}
    if q:
        result["q"] = q
    return result


@app.get("/itemsParam/")
async def items_param(q: str | None = None):
    results: dict = {"items": [{"item_id": "Foo"}, {"item_id": "Bar"}]}
    if q:
        results["q"] = q
    return results


@app.get("/itemsABC/")
async def items_abc(q: Annotated[str | None, Query(max_length=10)] = None):
    results: dict = {"items": [{"item_id": "Foo"}, {"item_id": "Bar"}]}
    if q:
        results["q"] = q
    return results


@app.get("/itemsNonAnnotated/")
async def items_non_annotated(q: str | None = Query(default=None, max_length=10)):
    results: dict = {"items": [{"item_id": "Foo"}, {"item_id": "Bar"}]}
    if q:
        results["q"] = q
    return results


@app.get("/itemsValidation/")
async def items_validation(q: Annotated[str | None, Query(min_length=3, max_length=10)] = None):
    results: dict = {"items": [{"item_id": "Foo"}, {"item_id": "Bar"}]}
    if q:
        results["q"] = q
    return results


@app.get("/itemsDefault/")
async def items_default(q: Annotated[str, Query(min_length=3)]):
    results: dict = {"items": [{"item_id": "Foo"}, {"item_id": "Bar"}]}
    if q:
        results["q"] = q
    return results


@app.get("/itemsStillRequired/")
async def items_still_required(q: Annotated[str | None, Query(min_length=3)]):
    results: dict = {"items": [{"item_id": "Foo"}, {"item_id": "Bar"}]}
    if q:
        results["q"] = q
    return results


@app.get("/itemsMultipleValue/")
async def items_multiple_value(q: Annotated[list[str] | None, Query()] = ["foo", "bar"]):
    return {"q": q}


@app.get("/itemsMultipleValuev2/")
async def items_multiple_value_v2(
    q: Annotated[str | None, Query(title="Query string", min_length=3)] = None,
):
    results: dict = {"items": [{"item_id": "Foo"}, {"item_id": "Bar"}]}
    if q:
        results["q"] = q
    return results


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


# ── Shared RAG ingest / status ────────────────────────────────────────────────

class IngestRequest(BaseModel):
    text: str
    source: str = "unknown"


@app.post("/rag/ingest", tags=["RAG Shared"])
async def rag_ingest(req: IngestRequest):
    """Ingest a document into the shared document store (available to all RAG types)."""
    result = ingest_graph.invoke({
        "raw_text": req.text, "metadata": {"source": req.source}, "chunks": [],
    })
    add_documents(result["chunks"])
    return {
        "chunks_added": len(result["chunks"]),
        "total_chunks_in_store": len(document_store),
        "chunk_previews": [c.page_content[:80] + "…" for c in result["chunks"]],
    }


@app.get("/rag/status", tags=["RAG Shared"])
async def rag_status():
    """Current state of the shared document store."""
    return {
        "total_chunks": len(document_store),
        "sources": sorted({c.metadata.get("source", "unknown") for c in document_store}),
    }


# ── News dataset endpoints ────────────────────────────────────────────────────

class NewsIngestRequest(BaseModel):
    limit: int = 500
    categories: list[str] | None = None


@app.post("/news/ingest", tags=["News Dataset"])
async def news_ingest(req: NewsIngestRequest):
    """Load articles from the local HuffPost news dataset into the shared store."""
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
    """List all 42 unique categories available in the news dataset."""
    try:
        cats = available_categories()
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    return {"total": len(cats), "categories": cats}


def main():
    print("Rags Multi-RAG API v2")


if __name__ == "__main__":
    main()
