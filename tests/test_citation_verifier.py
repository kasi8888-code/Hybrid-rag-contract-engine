"""Tests for Phase 5 Post-Generation Citation Verifier."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from hybrid_rag.api.app import app
from hybrid_rag.reasoning import (
    LLMRiskOutput,
    QuotedSpan,
    RiskAssessmentEngine,
    verify_citations,
)
from hybrid_rag.retrieval.baseline import SearchResult


def _make_chunk(chunk_id: str, score: float, text: str) -> SearchResult:
    return SearchResult(
        chunk_id=chunk_id,
        doc_id="contract-1",
        section_title="Liability",
        page_num=1,
        text=text,
        score=score,
    )


def test_verify_citations_passes_with_normalized_whitespace_and_quotes() -> None:
    chunks = [
        _make_chunk(
            "c1",
            0.95,
            "Liability   shall\nbe   unlimited\u00a0for “gross negligence” under this Agreement.",
        )
    ]
    llm_output = LLMRiskOutput(
        verdict="Contradiction",
        risk_level="High",
        explanation='The contract states "Liability shall be unlimited for "gross negligence" under this Agreement."',
        cited_chunk_ids=["c1", "c1"],
        cited_spans=[
            QuotedSpan(
                chunk_id="c1",
                quote='liability shall be unlimited for "gross negligence"',
            )
        ],
    )

    result = verify_citations(llm_output, chunks, top_k=5)
    assert result.is_verified is True
    assert result.verified_chunk_ids == ["c1"]
    assert result.ungrounded_chunk_ids == []
    assert len(result.verified_spans) == 1
    assert result.ungrounded_spans == []
    assert result.ungrounded_inline_quotes == []
    assert result.flags == []


def test_verify_citations_flags_and_strips_hallucinated_chunk_id_and_span() -> None:
    chunks = [
        _make_chunk("c1", 0.90, "Either party may terminate with 30 days written notice."),
        _make_chunk("c2", 0.80, "Governing law shall be the State of Delaware."),
    ]
    llm_output = LLMRiskOutput(
        verdict="Entailment",
        risk_level="Medium",
        explanation="Termination requires 30 days written notice.",
        cited_chunk_ids=["c1", "hallucinated_c99"],
        cited_spans=[
            QuotedSpan(chunk_id="c1", quote="30 days written notice"),
            QuotedSpan(chunk_id="c2", quote="90 days written notice"),
            QuotedSpan(chunk_id="hallucinated_c99", quote="anything"),
        ],
    )

    result = verify_citations(llm_output, chunks, top_k=5)
    assert result.is_verified is False
    assert result.verified_chunk_ids == ["c1"]
    assert result.ungrounded_chunk_ids == ["hallucinated_c99"]
    assert len(result.verified_spans) == 1
    assert result.verified_spans[0].chunk_id == "c1"
    assert len(result.ungrounded_spans) == 2
    assert len(result.flags) == 3


def test_verify_citations_restricts_to_top_5_chunks() -> None:
    chunks = [
        _make_chunk(f"c{i}", 1.0 - i * 0.1, f"Clause number {i} text content.")
        for i in range(1, 7)
    ]
    llm_output = LLMRiskOutput(
        verdict="Entailment",
        risk_level="Low",
        explanation="Based on clause 6.",
        cited_chunk_ids=["c1", "c6"],
        cited_spans=[QuotedSpan(chunk_id="c6", quote="Clause number 6 text content.")],
    )

    result = verify_citations(llm_output, chunks, top_k=5)
    assert result.is_verified is False
    assert result.verified_chunk_ids == ["c1"]
    assert result.ungrounded_chunk_ids == ["c6"]
    assert result.verified_spans == []
    assert len(result.ungrounded_spans) == 1


def test_verify_citations_detects_ungrounded_inline_quote_in_explanation() -> None:
    chunks = [_make_chunk("c1", 0.91, "Fees are due within thirty (30) days of invoice.")]
    llm_output = LLMRiskOutput(
        verdict="Contradiction",
        risk_level="Medium",
        explanation='The clause states "Fees are due within ninety (90) days of receipt."',
        cited_chunk_ids=["c1"],
    )

    result = verify_citations(llm_output, chunks, top_k=5)
    assert result.is_verified is False
    assert result.ungrounded_inline_quotes == ["Fees are due within ninety (90) days of receipt."]
    assert any("Inline quote in explanation" in flag for flag in result.flags)


def test_verify_citations_flags_positive_verdict_without_verified_citations() -> None:
    chunks = [_make_chunk("c1", 0.91, "Confidential information shall be protected for 5 years.")]
    llm_output = LLMRiskOutput(
        verdict="Entailment",
        risk_level="Low",
        explanation="Protected for 5 years.",
        cited_chunk_ids=["missing_id"],
    )

    result = verify_citations(llm_output, chunks, top_k=5)
    assert result.is_verified is False
    assert result.verified_chunk_ids == []
    assert any("no verified supporting citations" in flag for flag in result.flags)


def test_verify_citations_allows_not_mentioned_without_citations() -> None:
    chunks = [_make_chunk("c1", 0.85, "This agreement is governed by New York law.")]
    llm_output = LLMRiskOutput(
        verdict="Not Mentioned",
        risk_level="Low",
        explanation="The retrieved clauses do not mention GDPR.",
        cited_chunk_ids=[],
        cited_spans=[],
    )

    result = verify_citations(llm_output, chunks, top_k=5)
    assert result.is_verified is True
    assert result.flags == []


def test_engine_and_fastapi_assess_strip_ungrounded_citations(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeLLM:
        def analyze(self, query, chunks, rule=None):
            return LLMRiskOutput(
                verdict="Contradiction",
                risk_level="High",
                explanation="Liability is uncapped.",
                cited_chunk_ids=["c1", "fake_id"],
                cited_spans=[
                    QuotedSpan(chunk_id="c1", quote="Liability shall be unlimited."),
                    QuotedSpan(chunk_id="c1", quote="This quote does not exist."),
                ],
            )

    chunks = [_make_chunk("c1", 0.92, "Liability shall be unlimited.")]
    engine = RiskAssessmentEngine(llm_client=FakeLLM(), abstention_threshold=0.5)
    assessment = engine.assess_from_chunks("Liability is capped.", chunks)

    assert assessment.cited_chunk_ids == ["c1"]
    assert len(assessment.cited_spans) == 1
    assert assessment.cited_spans[0].quote == "Liability shall be unlimited."
    assert assessment.citation_verified is False
    assert assessment.citation_verification is not None
    assert assessment.citation_verification.ungrounded_chunk_ids == ["fake_id"]
    assert len(assessment.citation_verification.ungrounded_spans) == 1

    class FakeQdrant:
        def collection_exists(self, name: str) -> bool:
            return True

    monkeypatch.setattr("hybrid_rag.api.app.get_qdrant_client", lambda: FakeQdrant())
    monkeypatch.setattr("hybrid_rag.api.app._build_engine", lambda model, tau: engine)
    monkeypatch.setattr("hybrid_rag.reasoning.engine.hybrid_search", lambda **kwargs: chunks)

    client = TestClient(app)
    resp = client.post("/assess", json={"query": "Liability is capped."})
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["cited_chunk_ids"] == ["c1"]
    assert payload["citation_verified"] is False
    assert payload["citation_verification"]["ungrounded_chunk_ids"] == ["fake_id"]
