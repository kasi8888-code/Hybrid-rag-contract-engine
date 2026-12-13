"""Hybrid RRF fusion and Cross-Encoder reranking over Dense + BM25 retrieval."""

from collections import defaultdict
from functools import lru_cache

from fastembed.rerank.cross_encoder import TextCrossEncoder
from pydantic import BaseModel
from qdrant_client import QdrantClient

from hybrid_rag.retrieval.baseline import SearchResult, bm25_search, dense_search
from hybrid_rag.retrieval.qdrant_store import DEFAULT_COLLECTION_NAME

DEFAULT_RERANKER_MODEL = "BAAI/bge-reranker-base"
DEFAULT_RRF_K = 60


class HybridSearchTrace(BaseModel):
    """Full intermediate trace of the Hybrid RRF + Cross-Encoder pipeline."""

    query: str
    dense_top25: list[SearchResult]
    bm25_top25: list[SearchResult]
    rrf_top20: list[SearchResult]
    reranked_top5: list[SearchResult]


@lru_cache(maxsize=2)
def _get_reranker_model(model_name: str = DEFAULT_RERANKER_MODEL) -> TextCrossEncoder:
    """Load and cache the FastEmbed ONNX Cross-Encoder reranker."""
    return TextCrossEncoder(model_name=model_name)


def reciprocal_rank_fusion(
    dense_results: list[SearchResult],
    bm25_results: list[SearchResult],
    k: int = DEFAULT_RRF_K,
    top_k: int = 20,
    dense_weight: float = 1.0,
    bm25_weight: float = 1.0,
) -> list[SearchResult]:
    """Merge Dense and BM25 result lists in pure Python using weighted Reciprocal Rank Fusion.

    Formula:
        score(d) = sum_{list in [dense, bm25]} weight_list / (k + rank_list(d))
    where rank_list(d) is 1-based.
    """
    rrf_scores: dict[str, float] = defaultdict(float)
    best_record: dict[str, SearchResult] = {}

    for weight, result_list in ((dense_weight, dense_results), (bm25_weight, bm25_results)):
        for rank_idx, item in enumerate(result_list, start=1):
            rrf_scores[item.chunk_id] += weight / (k + rank_idx)
            if item.chunk_id not in best_record:
                best_record[item.chunk_id] = item

    sorted_ids = sorted(
        rrf_scores.keys(),
        key=lambda cid: rrf_scores[cid],
        reverse=True,
    )[:top_k]

    fused: list[SearchResult] = []
    for cid in sorted_ids:
        src = best_record[cid]
        fused.append(
            SearchResult(
                chunk_id=src.chunk_id,
                doc_id=src.doc_id,
                section_title=src.section_title,
                page_num=src.page_num,
                text=src.text,
                score=float(rrf_scores[cid]),
            )
        )
    return fused


def rerank_results(
    query: str,
    candidates: list[SearchResult],
    top_k: int = 5,
    model_name: str = DEFAULT_RERANKER_MODEL,
) -> list[SearchResult]:
    """Re-score candidate text chunks with a FastEmbed ONNX Cross-Encoder."""
    if not candidates:
        return []

    reranker = _get_reranker_model(model_name)
    documents = [c.text for c in candidates]
    scores = list(reranker.rerank(query=query, documents=documents))

    scored_pairs = sorted(
        zip(candidates, scores),
        key=lambda pair: float(pair[1]),
        reverse=True,
    )[:top_k]

    reranked: list[SearchResult] = []
    for item, ce_score in scored_pairs:
        reranked.append(
            SearchResult(
                chunk_id=item.chunk_id,
                doc_id=item.doc_id,
                section_title=item.section_title,
                page_num=item.page_num,
                text=item.text,
                score=float(ce_score),
            )
        )
    return reranked


def hybrid_search_with_trace(
    client: QdrantClient,
    query: str,
    retrieve_k: int = 25,
    fusion_k: int = 20,
    rerank_k: int = 5,
    rrf_k: int = DEFAULT_RRF_K,
    doc_id: str | None = None,
    section_titles: list[str] | None = None,
    dense_weight: float = 1.0,
    bm25_weight: float = 1.0,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    reranker_model: str = DEFAULT_RERANKER_MODEL,
) -> HybridSearchTrace:
    """Run Dense (25) + BM25 (25) -> RRF (20) -> Cross-Encoder (5) and return full trace."""
    dense_hits = dense_search(
        client=client,
        query=query,
        top_k=retrieve_k,
        doc_id=doc_id,
        section_titles=section_titles,
        collection_name=collection_name,
    )
    bm25_hits = bm25_search(
        client=client,
        query=query,
        top_k=retrieve_k,
        doc_id=doc_id,
        section_titles=section_titles,
        collection_name=collection_name,
    )
    rrf_hits = reciprocal_rank_fusion(
        dense_results=dense_hits,
        bm25_results=bm25_hits,
        k=rrf_k,
        top_k=fusion_k,
        dense_weight=dense_weight,
        bm25_weight=bm25_weight,
    )
    reranked_hits = rerank_results(
        query=query,
        candidates=rrf_hits,
        top_k=rerank_k,
        model_name=reranker_model,
    )
    return HybridSearchTrace(
        query=query,
        dense_top25=dense_hits,
        bm25_top25=bm25_hits,
        rrf_top20=rrf_hits,
        reranked_top5=reranked_hits,
    )


def hybrid_search(
    client: QdrantClient,
    query: str,
    retrieve_k: int = 25,
    fusion_k: int = 20,
    rerank_k: int = 5,
    rrf_k: int = DEFAULT_RRF_K,
    doc_id: str | None = None,
    section_titles: list[str] | None = None,
    dense_weight: float = 1.0,
    bm25_weight: float = 1.0,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    reranker_model: str = DEFAULT_RERANKER_MODEL,
    use_reranker: bool = True,
) -> list[SearchResult]:
    """Run Hybrid RRF (optionally + Cross-Encoder Reranker) and return final ranked results."""
    dense_hits = dense_search(
        client=client,
        query=query,
        top_k=retrieve_k,
        doc_id=doc_id,
        section_titles=section_titles,
        collection_name=collection_name,
    )
    bm25_hits = bm25_search(
        client=client,
        query=query,
        top_k=retrieve_k,
        doc_id=doc_id,
        section_titles=section_titles,
        collection_name=collection_name,
    )
    rrf_hits = reciprocal_rank_fusion(
        dense_results=dense_hits,
        bm25_results=bm25_hits,
        k=rrf_k,
        top_k=fusion_k,
        dense_weight=dense_weight,
        bm25_weight=bm25_weight,
    )
    if not use_reranker:
        return rrf_hits
    return rerank_results(
        query=query,
        candidates=rrf_hits,
        top_k=rerank_k,
        model_name=reranker_model,
    )
