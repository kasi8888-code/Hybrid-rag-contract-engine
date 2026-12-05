"""FastAPI server exposing baseline Dense and BM25 search endpoints."""

from typing import Literal
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from hybrid_rag.retrieval.baseline import SearchResult, bm25_search, dense_search
from hybrid_rag.retrieval.qdrant_store import DEFAULT_COLLECTION_NAME, get_qdrant_client

app = FastAPI(
    title="Faithfulness-First Hybrid RAG API",
    version="0.2.0",
    description="Phase 2 baseline Dense and BM25 retrieval over Qdrant.",
)


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    mode: Literal["dense", "bm25", "both"] = "both"
    top_k: int = Field(default=5, ge=1, le=50)
    doc_id: str | None = None


class SearchResponse(BaseModel):
    query: str
    mode: str
    dense_results: list[SearchResult] | None = None
    bm25_results: list[SearchResult] | None = None


@app.get("/health")
def health() -> dict:
    """Check Qdrant connectivity and indexed point count."""
    client = get_qdrant_client()
    if not client.collection_exists(DEFAULT_COLLECTION_NAME):
        return {"status": "ok", "collection": DEFAULT_COLLECTION_NAME, "points_count": 0}
    info = client.get_collection(DEFAULT_COLLECTION_NAME)
    return {
        "status": "ok",
        "collection": DEFAULT_COLLECTION_NAME,
        "points_count": info.points_count,
    }


@app.post("/search", response_model=SearchResponse)
def search(req: SearchRequest) -> SearchResponse:
    """Run Dense-only, BM25-only, or both baseline retrievers."""
    client = get_qdrant_client()
    if not client.collection_exists(DEFAULT_COLLECTION_NAME):
        raise HTTPException(
            status_code=503,
            detail=f"Qdrant collection '{DEFAULT_COLLECTION_NAME}' does not exist yet. Run index_corpus first.",
        )

    dense_res = (
        dense_search(client, req.query, top_k=req.top_k, doc_id=req.doc_id)
        if req.mode in ("dense", "both")
        else None
    )
    bm25_res = (
        bm25_search(client, req.query, top_k=req.top_k, doc_id=req.doc_id)
        if req.mode in ("bm25", "both")
        else None
    )
    return SearchResponse(
        query=req.query,
        mode=req.mode,
        dense_results=dense_res,
        bm25_results=bm25_res,
    )
