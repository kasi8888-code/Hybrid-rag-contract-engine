"""Baseline Dense-only and BM25-only retrievers backed by Qdrant."""

from functools import lru_cache
from fastembed import SparseTextEmbedding, TextEmbedding
from pydantic import BaseModel
from qdrant_client import QdrantClient, models

from hybrid_rag.retrieval.qdrant_store import (
    DEFAULT_COLLECTION_NAME,
    DENSE_MODEL_NAME,
    DENSE_VECTOR_NAME,
    SPARSE_MODEL_NAME,
    SPARSE_VECTOR_NAME,
)


class SearchResult(BaseModel):
    """Single retrieved chunk with similarity/BM25 score and provenance."""

    chunk_id: str
    doc_id: str
    section_title: str
    page_num: int
    text: str
    score: float


@lru_cache(maxsize=1)
def _get_dense_model() -> TextEmbedding:
    return TextEmbedding(model_name=DENSE_MODEL_NAME)


@lru_cache(maxsize=1)
def _get_sparse_model() -> SparseTextEmbedding:
    return SparseTextEmbedding(model_name=SPARSE_MODEL_NAME)


def _build_filter(
    doc_id: str | None,
    section_titles: list[str] | None = None,
) -> models.Filter | None:
    conditions: list[models.FieldCondition] = []
    if doc_id:
        conditions.append(
            models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))
        )
    if section_titles:
        conditions.append(
            models.FieldCondition(key="section_title", match=models.MatchAny(any=section_titles))
        )
    if not conditions:
        return None
    return models.Filter(must=conditions)


def _points_to_results(points: list[models.ScoredPoint]) -> list[SearchResult]:
    results: list[SearchResult] = []
    for pt in points:
        payload = pt.payload or {}
        results.append(
            SearchResult(
                chunk_id=payload.get("chunk_id", ""),
                doc_id=payload.get("doc_id", ""),
                section_title=payload.get("section_title", ""),
                page_num=int(payload.get("page_num", 1)),
                text=payload.get("text", ""),
                score=float(pt.score),
            )
        )
    return results


def dense_search(
    client: QdrantClient,
    query: str,
    top_k: int = 5,
    doc_id: str | None = None,
    section_titles: list[str] | None = None,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> list[SearchResult]:
    """Run Dense-only vector search using BAAI/bge-small-en-v1.5."""
    query_vec = next(_get_dense_model().query_embed(query)).tolist()
    response = client.query_points(
        collection_name=collection_name,
        query=query_vec,
        using=DENSE_VECTOR_NAME,
        query_filter=_build_filter(doc_id, section_titles=section_titles),
        limit=top_k,
        with_payload=True,
    )
    return _points_to_results(response.points)


def bm25_search(
    client: QdrantClient,
    query: str,
    top_k: int = 5,
    doc_id: str | None = None,
    section_titles: list[str] | None = None,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> list[SearchResult]:
    """Run BM25-only sparse lexical search using Qdrant/bm25."""
    sparse_vec = next(_get_sparse_model().query_embed(query))
    response = client.query_points(
        collection_name=collection_name,
        query=models.SparseVector(
            indices=sparse_vec.indices.tolist(),
            values=sparse_vec.values.tolist(),
        ),
        using=SPARSE_VECTOR_NAME,
        query_filter=_build_filter(doc_id, section_titles=section_titles),
        limit=top_k,
        with_payload=True,
    )
    return _points_to_results(response.points)
