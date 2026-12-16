"""Pydantic schemas for Phase 4 Risk Assessment and strict LLM JSON output."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Verdict = Literal["Entailment", "Contradiction", "Not Mentioned"]
RiskLevel = Literal["Low", "Medium", "High"]


class QuotedSpan(BaseModel):
    """A verbatim quoted span attributed to a specific retrieved chunk."""

    chunk_id: str = Field(..., min_length=1)
    quote: str = Field(..., min_length=1)


class CitationVerificationResult(BaseModel):
    """Deterministic post-generation verification report for LLM citations and quotes."""

    is_verified: bool
    top_k_checked: int = 5
    verified_chunk_ids: list[str] = Field(default_factory=list)
    ungrounded_chunk_ids: list[str] = Field(default_factory=list)
    verified_spans: list[QuotedSpan] = Field(default_factory=list)
    ungrounded_spans: list[QuotedSpan] = Field(default_factory=list)
    ungrounded_inline_quotes: list[str] = Field(default_factory=list)
    flags: list[str] = Field(default_factory=list)


class LLMRiskOutput(BaseModel):
    """Strict JSON schema enforced on the LLM Reasoning Engine output."""

    verdict: Verdict
    risk_level: RiskLevel
    explanation: str = Field(..., min_length=1)
    cited_chunk_ids: list[str] = Field(default_factory=list)
    cited_spans: list[QuotedSpan] = Field(default_factory=list)


class QueryTelemetry(BaseModel):
    """Per-query stage latencies, reranker scores, and LLM token usage."""

    retrieval_latency_ms: float | None = None
    rerank_latency_ms: float | None = None
    llm_latency_ms: float | None = None
    verification_latency_ms: float | None = None
    total_latency_ms: float = 0.0
    rerank_scores: list[float] = Field(default_factory=list)
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    model_name: str | None = None


class RiskAssessment(LLMRiskOutput):
    """Full Phase 4/5 Risk Assessment result including abstention, routing, and citation verification."""

    abstained: bool = False
    abstention_reason: str | None = None
    top_rerank_score: float | None = None
    rule_id: str | None = None
    routing_strategy: str | None = None
    citation_verified: bool = True
    citation_verification: CitationVerificationResult | None = None
    telemetry: QueryTelemetry | None = None
