"""ContractNLI benchmark, abstention threshold calibration, and scikit-learn metrics."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from datasets import load_from_disk
from pydantic import BaseModel, Field
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from hybrid_rag.ingestion.chunker import chunk_pages
from hybrid_rag.ingestion.schemas import ParsedPage
from hybrid_rag.reasoning.engine import OpenAICompatibleLLMClient, RiskAssessmentEngine
from hybrid_rag.retrieval.baseline import SearchResult
from hybrid_rag.retrieval.hybrid import rerank_results

NLI_LABELS: tuple[str, ...] = ("Entailment", "Contradiction", "Not Mentioned")

_LABEL_MAP = {
    "entailment": "Entailment",
    "contradiction": "Contradiction",
    "not mentioned": "Not Mentioned",
    "not_mentioned": "Not Mentioned",
    "notmentioned": "Not Mentioned",
    "neutral": "Not Mentioned",
}


@dataclass(frozen=True)
class ContractNLIExample:
    """Single ContractNLI premise-hypothesis-label record."""

    example_id: str
    contract_text: str
    hypothesis: str
    gold_label: str


class NLIEvalReport(BaseModel):
    """Quantified accuracy, hallucination, and abstention metrics on ContractNLI."""

    total_examples: int
    accuracy: float
    macro_f1: float
    weighted_f1: float
    false_positive_rate: float = Field(
        ...,
        description="Fraction of 'Not Mentioned' cases where model predicted Entailment or Contradiction.",
    )
    abstention_rate: float
    abstention_precision: float
    abstention_recall: float
    per_class: dict[str, dict[str, float]]
    confusion_matrix: list[list[int]]
    labels: list[str] = list(NLI_LABELS)


class CalibrationResult(BaseModel):
    """Result of sweeping candidate reranker thresholds tau."""

    best_threshold: float
    best_f1: float
    sweep: list[dict[str, float]]


def normalize_nli_label(label: str) -> str:
    """Normalize ContractNLI label strings into canonical 3-class names."""
    key = label.strip().lower()
    if key not in _LABEL_MAP:
        raise ValueError(f"Unsupported ContractNLI label: {label!r}")
    return _LABEL_MAP[key]


def load_contract_nli_split(
    dataset_dir: Path | str = Path("data/raw/contract_nli"),
    split: str = "dev",
    limit: int | None = None,
) -> list[ContractNLIExample]:
    """Load ContractNLI examples from a HuggingFace dataset directory on disk."""
    ds_dict = load_from_disk(str(dataset_dir))
    if split not in ds_dict:
        raise ValueError(f"Split {split!r} not found in {dataset_dir}. Available: {list(ds_dict.keys())}")

    ds = ds_dict[split]
    count = len(ds) if limit is None else min(limit, len(ds))
    examples: list[ContractNLIExample] = []
    for idx in range(count):
        row = ds[idx]
        examples.append(
            ContractNLIExample(
                example_id=f"{split}_{idx}",
                contract_text=row["sentence1"],
                hypothesis=row["sentence2"],
                gold_label=normalize_nli_label(row["gold_label"]),
            )
        )
    return examples


def compute_nli_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    abstained: Sequence[bool] | None = None,
) -> NLIEvalReport:
    """Compute 3-class ContractNLI metrics, false-positive rate, and abstention precision."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length.")
    if not y_true:
        raise ValueError("Cannot compute metrics on empty predictions.")

    labels = list(NLI_LABELS)
    acc = float(accuracy_score(y_true, y_pred))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        zero_division=0,
    )
    _, _, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    _, _, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()

    per_class = {
        label: {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
        for i, label in enumerate(labels)
    }

    # False-positive (hallucination) rate on 'Not Mentioned' ground truth
    not_mentioned_indices = [i for i, y in enumerate(y_true) if y == "Not Mentioned"]
    if not_mentioned_indices:
        fp_count = sum(1 for i in not_mentioned_indices if y_pred[i] != "Not Mentioned")
        false_positive_rate = fp_count / len(not_mentioned_indices)
    else:
        false_positive_rate = 0.0

    # Abstention precision & recall against 'Not Mentioned'
    if abstained is not None:
        if len(abstained) != len(y_true):
            raise ValueError("abstained must have the same length as y_true.")
        abstained_indices = [i for i, flag in enumerate(abstained) if flag]
        abstention_rate = len(abstained_indices) / len(y_true)
        true_abstentions = sum(1 for i in abstained_indices if y_true[i] == "Not Mentioned")
        abstention_precision = (
            true_abstentions / len(abstained_indices) if abstained_indices else 0.0
        )
        abstention_recall = (
            true_abstentions / len(not_mentioned_indices) if not_mentioned_indices else 0.0
        )
    else:
        abstention_rate = 0.0
        abstention_precision = 0.0
        abstention_recall = 0.0

    return NLIEvalReport(
        total_examples=len(y_true),
        accuracy=acc,
        macro_f1=float(macro_f1),
        weighted_f1=float(weighted_f1),
        false_positive_rate=float(false_positive_rate),
        abstention_rate=float(abstention_rate),
        abstention_precision=float(abstention_precision),
        abstention_recall=float(abstention_recall),
        per_class=per_class,
        confusion_matrix=cm,
    )


def calibrate_abstention_threshold(
    top_scores: Sequence[float],
    y_true: Sequence[str],
    thresholds: Sequence[float] | None = None,
) -> CalibrationResult:
    """Find the reranker score threshold tau maximizing F1 for catching 'Not Mentioned'."""
    if len(top_scores) != len(y_true) or not top_scores:
        raise ValueError("top_scores and y_true must be non-empty and of equal length.")

    scores_arr = np.asarray(top_scores, dtype=float)
    is_not_mentioned = np.asarray([1 if y == "Not Mentioned" else 0 for y in y_true], dtype=int)

    if thresholds is None:
        candidates = np.linspace(float(scores_arr.min()), float(scores_arr.max()), num=25)
    else:
        candidates = np.asarray(list(thresholds), dtype=float)

    best_tau = float(candidates[0])
    best_f1 = -1.0
    sweep: list[dict[str, float]] = []

    for tau in candidates:
        pred_abstain = (scores_arr < tau).astype(int)
        tp = int(np.sum((pred_abstain == 1) & (is_not_mentioned == 1)))
        fp = int(np.sum((pred_abstain == 1) & (is_not_mentioned == 0)))
        fn = int(np.sum((pred_abstain == 0) & (is_not_mentioned == 1)))

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        sweep.append(
            {
                "threshold": float(tau),
                "abstention_precision": float(prec),
                "abstention_recall": float(rec),
                "f1": float(f1),
            }
        )
        if f1 > best_f1:
            best_f1 = f1
            best_tau = float(tau)

    return CalibrationResult(
        best_threshold=best_tau,
        best_f1=float(max(best_f1, 0.0)),
        sweep=sweep,
    )


def _rank_contract_chunks(example: ContractNLIExample, top_k: int = 5) -> list[SearchResult]:
    """Chunk a ContractNLI contract and rerank chunks against its hypothesis."""
    clauses = chunk_pages(
        [ParsedPage(doc_id=example.example_id, page_num=1, markdown=example.contract_text)]
    )
    candidates = [
        SearchResult(
            chunk_id=c.chunk_id,
            doc_id=c.doc_id,
            section_title=c.section_title,
            page_num=c.page_num,
            text=c.text,
            score=0.0,
        )
        for c in clauses
    ]
    return rerank_results(query=example.hypothesis, candidates=candidates, top_k=top_k)


def evaluate_contract_nli(
    examples: Sequence[ContractNLIExample],
    engine: RiskAssessmentEngine,
    top_k: int = 5,
) -> tuple[NLIEvalReport, pd.DataFrame]:
    """Run the RiskAssessmentEngine over ContractNLI examples and return report + details."""
    y_true: list[str] = []
    y_pred: list[str] = []
    abstained_flags: list[bool] = []
    rows: list[dict[str, object]] = []

    total = len(examples)
    for idx, ex in enumerate(examples, start=1):
        ranked_chunks = _rank_contract_chunks(ex, top_k=top_k)
        plan = engine.router.route_query(ex.hypothesis, doc_id=ex.example_id)
        assessment = engine.assess_from_chunks(
            query=ex.hypothesis,
            chunks=ranked_chunks,
            routing_plan=plan,
        )
        y_true.append(ex.gold_label)
        y_pred.append(assessment.verdict)
        abstained_flags.append(assessment.abstained)
        rows.append(
            {
                "example_id": ex.example_id,
                "gold_label": ex.gold_label,
                "predicted_verdict": assessment.verdict,
                "abstained": assessment.abstained,
                "top_rerank_score": assessment.top_rerank_score,
                "risk_level": assessment.risk_level,
                "routing_strategy": assessment.routing_strategy,
                "cited_chunk_ids": ",".join(assessment.cited_chunk_ids),
            }
        )
        if idx == 1 or idx % 5 == 0 or idx == total:
            print(f"Evaluated {idx}/{total}...", flush=True)

    report = compute_nli_metrics(y_true=y_true, y_pred=y_pred, abstained=abstained_flags)
    return report, pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Phase 4 Risk Engine on ContractNLI")
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/raw/contract_nli"))
    parser.add_argument("--split", type=str, default="dev", choices=["train", "dev", "test"])
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--threshold", type=float, default=0.0)
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="LLM model name (defaults to LLM_MODEL env var, or provider default for Groq/OpenAI)",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("data/processed/contract_nli_eval_results.csv"),
    )
    args = parser.parse_args()

    examples = load_contract_nli_split(
        dataset_dir=args.dataset_dir,
        split=args.split,
        limit=args.limit,
    )
    llm_client = OpenAICompatibleLLMClient(model=args.model)
    engine = RiskAssessmentEngine(
        llm_client=llm_client,
        abstention_threshold=args.threshold,
    )
    report, df = evaluate_contract_nli(examples=examples, engine=engine)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output_csv, index=False)
    print(report.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
