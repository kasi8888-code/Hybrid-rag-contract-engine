"""Unit tests for Phase 6 stage-level profiling summary and telemetry schemas."""

from __future__ import annotations

from hybrid_rag.evaluation.profile_pipeline import compute_profiling_summary
from hybrid_rag.reasoning.schemas import QueryTelemetry
from hybrid_rag.retrieval.baseline import SearchResult
from hybrid_rag.retrieval.hybrid import rerank_results


def test_compute_profiling_summary_stage_percentiles_and_cost() -> None:
    records = [
        {
            "abstained": False,
            "retrieval_latency_ms": 400.0,
            "rerank_latency_ms": 1200.0,
            "llm_latency_ms": 2000.0,
            "verification_latency_ms": 0.4,
            "total_latency_ms": 3600.4,
            "prompt_tokens": 2000,
            "completion_tokens": 500,
            "total_tokens": 2500,
        },
        {
            "abstained": True,
            "retrieval_latency_ms": 600.0,
            "rerank_latency_ms": 1800.0,
            "llm_latency_ms": None,
            "verification_latency_ms": None,
            "total_latency_ms": 2400.0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        },
    ]

    summary = compute_profiling_summary(
        records,
        rules_per_contract=7,
        input_cost_per_1m=0.15,
        output_cost_per_1m=0.60,
        warmup_ms=5000.0,
    )

    assert summary["total_queries"] == 2
    assert summary["abstained_queries"] == 1
    assert summary["abstention_rate"] == 0.5
    assert summary["stage_latency_ms"]["retrieval"]["p50"] == 500.0
    assert summary["stage_latency_ms"]["rerank"]["p50"] == 1500.0
    assert summary["stage_latency_ms"]["llm"]["p50"] == 2000.0
    assert summary["tokens_and_cost"]["avg_total_tokens_per_query"] == 1250.0
    assert summary["tokens_and_cost"]["avg_total_tokens_per_contract_review"] == 8750.0
    assert summary["tokens_and_cost"]["avg_cost_per_contract_review_usd"] > 0.0


def test_query_telemetry_includes_rerank_latency_ms() -> None:
    tel = QueryTelemetry(
        retrieval_latency_ms=512.3,
        rerank_latency_ms=1420.5,
        llm_latency_ms=3100.0,
        verification_latency_ms=0.5,
        total_latency_ms=5033.3,
    )
    assert tel.rerank_latency_ms == 1420.5


def test_rerank_results_truncates_only_model_input_and_preserves_full_text(monkeypatch) -> None:
    captured_docs: list[str] = []

    class _FakeReranker:
        def rerank(self, query: str, documents: list[str]):
            captured_docs.extend(documents)
            return [0.9 for _ in documents]

    monkeypatch.setattr("hybrid_rag.retrieval.hybrid._get_reranker_model", lambda _m: _FakeReranker())

    long_text = "A" * 2500
    candidates = [
        SearchResult(
            chunk_id="doc1::p1::c0001",
            doc_id="doc1",
            section_title="Liability",
            page_num=1,
            text=long_text,
            score=0.5,
        )
    ]

    reranked = rerank_results("liability", candidates, top_k=1, max_doc_chars=1500)
    assert len(captured_docs[0]) == 1500
    assert len(reranked[0].text) == 2500
