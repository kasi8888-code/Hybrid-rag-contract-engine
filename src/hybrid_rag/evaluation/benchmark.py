"""Automated ACORD benchmark runner comparing 4 retrieval pipelines with ranx."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from qdrant_client import QdrantClient

try:
    from ranx import Qrels, Run, evaluate as ranx_evaluate

    HAS_RANX = True
except ImportError:
    HAS_RANX = False

from hybrid_rag.ingestion.schemas import ClauseChunk
from hybrid_rag.retrieval.baseline import SearchResult, bm25_search, dense_search
from hybrid_rag.retrieval.hybrid import (
    DEFAULT_RERANKER_MODEL,
    DEFAULT_RRF_K,
    reciprocal_rank_fusion,
    rerank_results,
)
from hybrid_rag.retrieval.indexer import index_chunks
from hybrid_rag.retrieval.qdrant_store import get_qdrant_client

METRICS = ["ndcg@5", "ndcg@10", "recall@5", "precision@5", "mrr"]


def load_acord_split(
    acord_dir: Path = Path("data/raw/acord"),
    split: str = "test",
) -> tuple[list[ClauseChunk], dict[str, str], dict[str, dict[str, int]]]:
    """Load ACORD corpus, queries, and qrels for a given split ('test', 'valid', 'train')."""
    corpus_path = acord_dir / "corpus.jsonl"
    queries_path = acord_dir / "queries.jsonl"
    qrels_path = acord_dir / "qrels" / f"{split}.tsv"

    if not corpus_path.exists() or not queries_path.exists() or not qrels_path.exists():
        raise FileNotFoundError(
            f"ACORD files not found in {acord_dir}. Run fetch_datasets.py first."
        )

    qrels_dict: dict[str, dict[str, int]] = {}
    with qrels_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            qid = row["query-id"].strip()
            cid = row["corpus-id"].strip()
            score = int(float(row["score"]))
            if score > 0:
                qrels_dict.setdefault(qid, {})[cid] = score

    queries: dict[str, str] = {}
    with queries_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            qid = obj["_id"]
            if qid in qrels_dict:
                queries[qid] = obj["text"]

    chunks: list[ClauseChunk] = []
    with corpus_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            cid = obj["_id"]
            text = (obj.get("text") or "").strip()
            if not text:
                continue
            chunks.append(
                ClauseChunk(
                    chunk_id=cid,
                    doc_id=cid,
                    section_title=obj.get("title") or "ACORD Clause",
                    page_num=1,
                    text=text,
                )
            )

    return chunks, queries, qrels_dict


def _evaluate_fallback(
    qrels_dict: dict[str, dict[str, int]],
    run_dict: dict[str, dict[str, float]],
    metrics: list[str],
) -> dict[str, float]:
    """Compute standard IR metrics (NDCG@k, Recall@k, Precision@k, MRR) when ranx is absent."""
    totals: dict[str, list[float]] = {m: [] for m in metrics}

    for qid, rels in qrels_dict.items():
        if not rels:
            continue
        ranked = sorted(
            run_dict.get(qid, {}).items(),
            key=lambda kv: kv[1],
            reverse=True,
        )
        ranked_ids = [doc_id for doc_id, _ in ranked]

        for metric in metrics:
            if metric == "mrr":
                rr = 0.0
                for idx, doc_id in enumerate(ranked_ids, start=1):
                    if rels.get(doc_id, 0) > 0:
                        rr = 1.0 / idx
                        break
                totals[metric].append(rr)
            elif metric.startswith("recall@"):
                k = int(metric.split("@")[1])
                hits = sum(1 for doc_id in ranked_ids[:k] if rels.get(doc_id, 0) > 0)
                totals[metric].append(hits / len(rels))
            elif metric.startswith("precision@"):
                k = int(metric.split("@")[1])
                hits = sum(1 for doc_id in ranked_ids[:k] if rels.get(doc_id, 0) > 0)
                totals[metric].append(hits / k)
            elif metric.startswith("ndcg@"):
                k = int(metric.split("@")[1])
                dcg = sum(
                    (2 ** rels.get(doc_id, 0) - 1) / np.log2(idx + 1)
                    for idx, doc_id in enumerate(ranked_ids[:k], start=1)
                    if rels.get(doc_id, 0) > 0
                )
                ideal_rels = sorted(rels.values(), reverse=True)[:k]
                idcg = sum(
                    (2 ** r - 1) / np.log2(idx + 1)
                    for idx, r in enumerate(ideal_rels, start=1)
                )
                totals[metric].append(float(dcg / idcg) if idcg > 0 else 0.0)

    return {m: float(np.mean(vals)) if vals else 0.0 for m, vals in totals.items()}


def _evaluate_run(
    qrels_dict: dict[str, dict[str, int]],
    run_dict: dict[str, dict[str, float]],
    metrics: list[str],
) -> dict[str, float]:
    """Evaluate a run using ranx when installed, or the NumPy fallback otherwise."""
    if HAS_RANX:
        return ranx_evaluate(Qrels(qrels_dict), Run(run_dict), metrics)
    return _evaluate_fallback(qrels_dict, run_dict, metrics)


def _results_to_run_dict(results: list[SearchResult]) -> dict[str, float]:
    """Convert a ranked SearchResult list into {doc_id: score} for ranx."""
    run_entry: dict[str, float] = {}
    for res in results:
        if res.chunk_id not in run_entry:
            run_entry[res.chunk_id] = float(res.score)
    return run_entry


def run_acord_benchmark(
    client: QdrantClient,
    acord_dir: Path = Path("data/raw/acord"),
    split: str = "test",
    collection_name: str = "acord_benchmark",
    recreate_index: bool = False,
    retrieve_k: int = 25,
    fusion_k: int = 20,
    rerank_k: int = 20,
    rrf_k: int = DEFAULT_RRF_K,
    reranker_model: str = DEFAULT_RERANKER_MODEL,
    max_queries: int = 0,
    output_csv: Path = Path("data/processed/acord_benchmark_results.csv"),
) -> pd.DataFrame:
    """Index ACORD corpus if needed and benchmark 4 retrieval pipelines on ACORD test qrels."""
    chunks, queries, qrels_dict = load_acord_split(acord_dir=acord_dir, split=split)

    if recreate_index or not client.collection_exists(collection_name):
        print(f"Indexing {len(chunks)} ACORD clauses into '{collection_name}'...")
        index_chunks(
            client=client,
            chunks=chunks,
            collection_name=collection_name,
            recreate=recreate_index,
        )
    else:
        info = client.get_collection(collection_name)
        print(f"Using existing collection '{collection_name}' ({info.points_count} points).")

    query_items = list(queries.items())
    if max_queries > 0:
        query_items = query_items[:max_queries]

    active_qids = {qid for qid, _ in query_items}
    filtered_qrels = {qid: qrels_dict[qid] for qid in active_qids if qid in qrels_dict}
    if not HAS_RANX:
        print("Note: 'ranx' not installed; using built-in NumPy IR metric evaluator.")

    runs: dict[str, dict[str, dict[str, float]]] = {
        "1_BM25_Only": {},
        "2_Dense_Only": {},
        "3_Hybrid_RRF": {},
        "4_Hybrid_RRF_Rerank": {},
    }

    total_q = len(query_items)
    for idx, (qid, qtext) in enumerate(query_items, start=1):
        bm25_hits = bm25_search(
            client=client,
            query=qtext,
            top_k=retrieve_k,
            collection_name=collection_name,
        )
        dense_hits = dense_search(
            client=client,
            query=qtext,
            top_k=retrieve_k,
            collection_name=collection_name,
        )
        rrf_hits = reciprocal_rank_fusion(
            dense_results=dense_hits,
            bm25_results=bm25_hits,
            k=rrf_k,
            top_k=fusion_k,
        )
        reranked_hits = rerank_results(
            query=qtext,
            candidates=rrf_hits,
            top_k=rerank_k,
            model_name=reranker_model,
        )

        runs["1_BM25_Only"][qid] = _results_to_run_dict(bm25_hits)
        runs["2_Dense_Only"][qid] = _results_to_run_dict(dense_hits)
        runs["3_Hybrid_RRF"][qid] = _results_to_run_dict(rrf_hits)
        runs["4_Hybrid_RRF_Rerank"][qid] = _results_to_run_dict(reranked_hits)

        if idx % 10 == 0 or idx == total_q:
            print(f"Evaluated {idx}/{total_q} queries...")

    rows: list[dict[str, object]] = []
    for pipeline_name, run_dict in runs.items():
        scores = _evaluate_run(filtered_qrels, run_dict, METRICS)
        row: dict[str, object] = {"pipeline": pipeline_name, "num_queries": total_q}
        for metric in METRICS:
            row[metric] = float(np.round(scores[metric], 4))
        rows.append(row)

    df = pd.DataFrame(rows)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"\nSaved benchmark results to {output_csv}")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ACORD 4-pipeline retrieval benchmark.")
    parser.add_argument("--acord-dir", type=Path, default=Path("data/raw/acord"))
    parser.add_argument("--split", type=str, default="test", choices=["train", "valid", "test"])
    parser.add_argument("--collection", type=str, default="acord_benchmark")
    parser.add_argument("--qdrant-url", type=str, default="http://localhost:6333")
    parser.add_argument(
        "--qdrant-path",
        type=str,
        default=None,
        help="Optional local Qdrant storage path (e.g. data/qdrant_local) instead of server URL",
    )
    parser.add_argument("--recreate", action="store_true", help="Rebuild ACORD Qdrant collection")
    parser.add_argument("--reranker-model", type=str, default=DEFAULT_RERANKER_MODEL)
    parser.add_argument("--max-queries", type=int, default=0, help="Cap queries (0 = all)")
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("data/processed/acord_benchmark_results.csv"),
    )
    args = parser.parse_args()

    client = get_qdrant_client(url=args.qdrant_url, path=args.qdrant_path)
    df = run_acord_benchmark(
        client=client,
        acord_dir=args.acord_dir,
        split=args.split,
        collection_name=args.collection,
        recreate_index=args.recreate,
        reranker_model=args.reranker_model,
        max_queries=args.max_queries,
        output_csv=args.output_csv,
    )
    print("\n=== ACORD Benchmark Results ===")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
