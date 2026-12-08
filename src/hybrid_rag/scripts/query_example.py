"""CLI demo to trace a single query through Dense (25), BM25 (25), RRF (20), and Rerank (5)."""

import argparse

from hybrid_rag.retrieval.baseline import SearchResult
from hybrid_rag.retrieval.hybrid import DEFAULT_RERANKER_MODEL, hybrid_search_with_trace
from hybrid_rag.retrieval.qdrant_store import DEFAULT_COLLECTION_NAME, get_qdrant_client


def _print_stage(title: str, results: list[SearchResult], preview_chars: int = 120) -> None:
    print(f"\n{'=' * 72}")
    print(f"{title} (count={len(results)})")
    print("=" * 72)
    for rank, item in enumerate(results, start=1):
        snippet = " ".join(item.text.split())[:preview_chars]
        print(
            f"{rank:2d}. [score={item.score:.6f}] id={item.chunk_id} "
            f"| section={item.section_title} | {snippet}..."
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Trace one query through Top-25 Dense, Top-25 BM25, Top-20 RRF, and Top-5 Reranker."
    )
    parser.add_argument(
        "--query",
        type=str,
        default="What are the governing law and termination notice requirements?",
        help="Query string to test",
    )
    parser.add_argument("--collection", type=str, default=DEFAULT_COLLECTION_NAME)
    parser.add_argument("--qdrant-url", type=str, default="http://localhost:6333")
    parser.add_argument(
        "--qdrant-path",
        type=str,
        default=None,
        help="Optional local Qdrant storage path (e.g. data/qdrant_local)",
    )
    parser.add_argument("--doc-id", type=str, default=None, help="Optional doc_id filter")
    parser.add_argument("--reranker-model", type=str, default=DEFAULT_RERANKER_MODEL)
    args = parser.parse_args()

    client = get_qdrant_client(url=args.qdrant_url, path=args.qdrant_path)
    if not client.collection_exists(args.collection):
        raise SystemExit(
            f"Collection '{args.collection}' does not exist. "
            "Run index_corpus.py or benchmark.py first."
        )

    trace = hybrid_search_with_trace(
        client=client,
        query=args.query,
        retrieve_k=25,
        fusion_k=20,
        rerank_k=5,
        doc_id=args.doc_id,
        collection_name=args.collection,
        reranker_model=args.reranker_model,
    )

    print(f"Query: {trace.query}")
    print(f"Cross-Encoder Model: {args.reranker_model}")
    _print_stage("Stage 1a: Dense-only Top-25 (BAAI/bge-small-en-v1.5)", trace.dense_top25)
    _print_stage("Stage 1b: Sparse/BM25-only Top-25 (Qdrant/bm25)", trace.bm25_top25)
    _print_stage("Stage 2: Hybrid RRF Top-20 (k=60)", trace.rrf_top20)
    _print_stage(f"Stage 3: Cross-Encoder Reranked Top-5 ({args.reranker_model})", trace.reranked_top5)


if __name__ == "__main__":
    main()
