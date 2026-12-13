"""Phase 4 Abstention Gate and LLM Reasoning Engine package."""

from hybrid_rag.reasoning.abstention import (
    DEFAULT_ABSTENTION_THRESHOLD,
    AbstentionDecision,
    build_abstained_assessment,
    check_abstention,
)
from hybrid_rag.reasoning.citation_verifier import (
    DEFAULT_VERIFICATION_TOP_K,
    extract_inline_quotes,
    normalize_for_matching,
    verify_citations,
)
from hybrid_rag.reasoning.engine import (
    LLMReasoningClient,
    OpenAICompatibleLLMClient,
    RiskAssessmentEngine,
    format_evidence_prompt,
)
from hybrid_rag.reasoning.schemas import (
    CitationVerificationResult,
    LLMRiskOutput,
    QueryTelemetry,
    QuotedSpan,
    RiskAssessment,
    RiskLevel,
    Verdict,
)

__all__ = [
    "AbstentionDecision",
    "CitationVerificationResult",
    "DEFAULT_ABSTENTION_THRESHOLD",
    "DEFAULT_VERIFICATION_TOP_K",
    "LLMReasoningClient",
    "LLMRiskOutput",
    "OpenAICompatibleLLMClient",
    "QueryTelemetry",
    "QuotedSpan",
    "RiskAssessment",
    "RiskAssessmentEngine",
    "RiskLevel",
    "Verdict",
    "build_abstained_assessment",
    "check_abstention",
    "extract_inline_quotes",
    "format_evidence_prompt",
    "normalize_for_matching",
    "verify_citations",
]
