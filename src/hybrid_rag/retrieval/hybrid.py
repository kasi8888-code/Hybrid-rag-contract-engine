"""Hybrid RRF fusion and Cross-Encoder reranking over Dense + BM25 retrieval."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import time

from fastembed.rerank.cross_encoder import TextCrossEncoder
from pydantic import BaseModel
from qdrant_client import QdrantClient

from hybrid_rag.retrieval.baseline import SearchResult, bm25_search, dense_search
from hybrid_rag.retrieval.qdrant_store import DEFAULT_COLLECTION_NAME

DEFAULT_RERANKER_MODEL = "BAAI/bge-reranker-base"
DEFAULT_RRF_K = 60
DEFAULT_RERANK_MAX_CHARS = 1500


class HybridSearchTrace(BaseModel):
    """Full intermediate trace of the Hybrid RRF + Cross-Encoder pipeline."""

    query: str
    dense_top25: list[SearchResult]
    bm25_top25: list[SearchResult]
    rrf_top20: list[SearchResult]
    reranked_top5: list[SearchResult]
    retrieval_latency_ms: float = 0.0
    rerank_latency_ms: float = 0.0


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
    max_doc_chars: int = DEFAULT_RERANK_MAX_CHARS,
) -> list[SearchResult]:
    """Re-score candidate text chunks with a FastEmbed ONNX Cross-Encoder."""
    if not candidates:
        return []

    reranker = _get_reranker_model(model_name)
    # Cap reranker input length to match the 512-token Cross-Encoder window;
    # full chunk text is preserved on the returned SearchResult objects.
    documents = [c.text[:max_doc_chars] if max_doc_chars > 0 else c.text for c in candidates]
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


def _is_local_qdrant(client: QdrantClient) -> bool:
    """Return True if client is backed by local disk/memory (non-thread-safe file lock)."""
    inner = getattr(client, "_client", None)
    return inner is not None and type(inner).__name__ == "QdrantLocal"


def _fetch_dense_and_bm25(
    *,
    client: QdrantClient,
    query: str,
    retrieve_k: int,
    doc_id: str | None,
    section_titles: list[str] | None,
    collection_name: str,
) -> tuple[list[SearchResult], list[SearchResult]]:
    """Run Dense and BM25 searches concurrently for remote Qdrant, sequentially for local."""
    if _is_local_qdrant(client):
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
        return dense_hits, bm25_hits

    with ThreadPoolExecutor(max_workers=2) as pool:
        f_dense = pool.submit(
            dense_search,
            client=client,
            query=query,
            top_k=retrieve_k,
            doc_id=doc_id,
            section_titles=section_titles,
            collection_name=collection_name,
        )
        f_bm25 = pool.submit(
            bm25_search,
            client=client,
            query=query,
            top_k=retrieve_k,
            doc_id=doc_id,
            section_titles=section_titles,
            collection_name=collection_name,
        )
        return f_dense.result(), f_bm25.result()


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
    t_ret_start = time.perf_counter()
    dense_hits, bm25_hits = _fetch_dense_and_bm25(
        client=client,
        query=query,
        retrieve_k=retrieve_k,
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
    retrieval_latency_ms = (time.perf_counter() - t_ret_start) * 1000.0

    t_rerank_start = time.perf_counter()
    reranked_hits = rerank_results(
        query=query,
        candidates=rrf_hits,
        top_k=rerank_k,
        model_name=reranker_model,
    )
    rerank_latency_ms = (time.perf_counter() - t_rerank_start) * 1000.0
    return HybridSearchTrace(
        query=query,
        dense_top25=dense_hits,
        bm25_top25=bm25_hits,
        rrf_top20=rrf_hits,
        reranked_top5=reranked_hits,
        retrieval_latency_ms=round(retrieval_latency_ms, 2),
        rerank_latency_ms=round(rerank_latency_ms, 2),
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
    dense_hits, bm25_hits = _fetch_dense_and_bm25(
        client=client,
        query=query,
        retrieve_k=retrieve_k,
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
