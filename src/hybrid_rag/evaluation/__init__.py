"""Evaluation benchmarks for Phase 3 (ACORD) and Phase 4 (ContractNLI)."""

from hybrid_rag.evaluation.contract_nli_eval import (
    NLI_LABELS,
    CalibrationResult,
    ContractNLIExample,
    NLIEvalReport,
    calibrate_abstention_threshold,
    compute_nli_metrics,
    evaluate_contract_nli,
    load_contract_nli_split,
)

__all__ = [
    "CalibrationResult",
    "ContractNLIExample",
    "NLI_LABELS",
    "NLIEvalReport",
    "calibrate_abstention_threshold",
    "compute_nli_metrics",
    "evaluate_contract_nli",
    "load_contract_nli_split",
]
