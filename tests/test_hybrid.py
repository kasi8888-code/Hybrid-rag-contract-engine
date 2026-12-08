"""Unit tests for Phase 3 Hybrid RRF, Cross-Encoder Reranker, and IR evaluation."""

from pathlib import Path

import pytest

from hybrid_rag.evaluation.benchmark import _evaluate_fallback, load_acord_split
from hybrid_rag.retrieval.baseline import SearchResult
from hybrid_rag.retrieval.hybrid import reciprocal_rank_fusion, rerank_results


def _make_result(chunk_id: str, score: float = 1.0, text: str | None = None) -> SearchResult:
    return SearchResult(
        chunk_id=chunk_id,
        doc_id="doc-1",
        section_title="Section 1",
        page_num=1,
        text=text or f"Clause text for {chunk_id}",
        score=score,
    )


def test_reciprocal_rank_fusion_formula_and_dedup() -> None:
    dense = [_make_result("a", 0.9), _make_result("b", 0.8), _make_result("c", 0.7)]
    bm25 = [_make_result("b", 12.0), _make_result("d", 10.0), _make_result("a", 8.0)]

    fused = reciprocal_rank_fusion(dense, bm25, k=60, top_k=20)
    ids = [r.chunk_id for r in fused]

    # b: 1/62 + 1/61, a: 1/61 + 1/63 -> b > a > d (1/62) > c (1/63)
    assert ids == ["b", "a", "d", "c"]
    assert fused[0].score == pytest.approx(1 / 62 + 1 / 61)
    assert fused[1].score == pytest.approx(1 / 61 + 1 / 63)
    assert fused[2].score == pytest.approx(1 / 62)
    assert fused[3].score == pytest.approx(1 / 63)


def test_reciprocal_rank_fusion_respects_top_k() -> None:
    dense = [_make_result(f"d_{i}") for i in range(25)]
    bm25 = [_make_result(f"b_{i}") for i in range(25)]

    fused = reciprocal_rank_fusion(dense, bm25, k=60, top_k=20)
    assert len(fused) == 20


def test_rerank_results_orders_by_cross_encoder_score(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeCrossEncoder:
        def rerank(self, query: str, documents: list[str]) -> list[float]:
            return [0.1, 0.95, 0.4, 0.8]

    monkeypatch.setattr(
        "hybrid_rag.retrieval.hybrid._get_reranker_model",
        lambda model_name: FakeCrossEncoder(),
    )

    candidates = [_make_result("c1"), _make_result("c2"), _make_result("c3"), _make_result("c4")]
    reranked = rerank_results("test query", candidates, top_k=2)

    assert [r.chunk_id for r in reranked] == ["c2", "c4"]
    assert reranked[0].score == pytest.approx(0.95)
    assert reranked[1].score == pytest.approx(0.8)


def test_evaluate_fallback_metrics() -> None:
    qrels = {"q1": {"d1": 2, "d2": 1}}
    run = {"q1": {"d2": 0.9, "d3": 0.8, "d1": 0.7}}

    scores = _evaluate_fallback(
        qrels,
        run,
        ["ndcg@5", "ndcg@10", "recall@5", "precision@5", "mrr"],
    )
    assert scores["mrr"] == pytest.approx(1.0)
    assert scores["recall@5"] == pytest.approx(1.0)
    assert scores["precision@5"] == pytest.approx(2 / 5)
    assert 0.0 < scores["ndcg@5"] <= 1.0
    assert scores["ndcg@5"] == pytest.approx(scores["ndcg@10"])


def test_load_acord_split_reads_extracted_dataset() -> None:
    acord_dir = Path("data/raw/acord")
    if not acord_dir.exists():
        pytest.skip("ACORD dataset not extracted in data/raw/acord")

    chunks, queries, qrels = load_acord_split(acord_dir=acord_dir, split="test")
    assert len(chunks) == 3931
    assert len(queries) > 0
    assert all(qid in qrels for qid in queries)
