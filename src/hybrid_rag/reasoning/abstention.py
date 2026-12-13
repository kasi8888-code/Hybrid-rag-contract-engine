"""Pre-Generation Abstention Gate calibrated on Cross-Encoder reranker scores."""

from __future__ import annotations

from pydantic import BaseModel

from hybrid_rag.reasoning.schemas import RiskAssessment
from hybrid_rag.retrieval.baseline import SearchResult

DEFAULT_ABSTENTION_THRESHOLD = -0.4


class AbstentionDecision(BaseModel):
    """Result of evaluating the pre-generation abstention threshold."""

    should_abstain: bool
    top_score: float | None = None
    threshold: float
    reason: str


def check_abstention(
    reranked_results: list[SearchResult],
    threshold: float = DEFAULT_ABSTENTION_THRESHOLD,
) -> AbstentionDecision:
    """Return should_abstain=True when evidence is missing or below threshold tau."""
    if not reranked_results:
        return AbstentionDecision(
            should_abstain=True,
            top_score=None,
            threshold=threshold,
            reason="Insufficient Evidence: no candidate chunks retrieved.",
        )

    top_score = max(float(item.score) for item in reranked_results)
    if top_score < threshold:
        return AbstentionDecision(
            should_abstain=True,
            top_score=top_score,
            threshold=threshold,
            reason=(
                f"Insufficient Evidence: top reranker score ({top_score:.4f}) "
                f"is below threshold tau ({threshold:.4f})."
            ),
        )

    return AbstentionDecision(
        should_abstain=False,
        top_score=top_score,
        threshold=threshold,
        reason=(
            f"Sufficient evidence: top reranker score ({top_score:.4f}) "
            f">= threshold tau ({threshold:.4f})."
        ),
    )


def build_abstained_assessment(
    decision: AbstentionDecision,
    rule_id: str | None = None,
    routing_strategy: str | None = None,
) -> RiskAssessment:
    """Construct a grounded 'Insufficient Evidence' RiskAssessment without calling the LLM."""
    return RiskAssessment(
        verdict="Not Mentioned",
        risk_level="Low",
        explanation="Insufficient Evidence",
        cited_chunk_ids=[],
        abstained=True,
        abstention_reason=decision.reason,
        top_rerank_score=decision.top_score,
        rule_id=rule_id,
        routing_strategy=routing_strategy,
    )
