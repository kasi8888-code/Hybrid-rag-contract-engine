"""Phase 6 performance profiler: P50/P95 stage latencies and token cost per contract review."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from hybrid_rag.playbook import QueryRouter, load_playbook
from hybrid_rag.reasoning import OpenAICompatibleLLMClient, RiskAssessmentEngine
from hybrid_rag.retrieval.qdrant_store import DEFAULT_COLLECTION_NAME, get_qdrant_client

DEFAULT_OUTPUT_CSV = Path("data/processed/profiling_results.csv")
DEFAULT_SUMMARY_JSON = Path("data/processed/profiling_summary.json")


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    return round(float(np.percentile(values, q)), 2)


def compute_profiling_summary(
    records: list[dict[str, Any]],
    *,
    rules_per_contract: int = 7,
    input_cost_per_1m: float = 0.15,
    output_cost_per_1m: float = 0.60,
    warmup_ms: float | None = None,
) -> dict[str, Any]:
    """Aggregate P50/P95 stage latencies and average token cost from per-query records."""
    retrieval_ms = [float(r["retrieval_latency_ms"]) for r in records if r.get("retrieval_latency_ms") is not None]
    rerank_ms = [float(r["rerank_latency_ms"]) for r in records if r.get("rerank_latency_ms") is not None]
    llm_ms = [float(r["llm_latency_ms"]) for r in records if r.get("llm_latency_ms") is not None]
    verify_ms = [float(r["verification_latency_ms"]) for r in records if r.get("verification_latency_ms") is not None]
    total_ms = [float(r["total_latency_ms"]) for r in records if r.get("total_latency_ms") is not None]

    abstained_count = sum(1 for r in records if r.get("abstained"))
    llm_calls = [r for r in records if not r.get("abstained")]

    prompt_tokens_all = [int(r.get("prompt_tokens") or 0) for r in records]
    completion_tokens_all = [int(r.get("completion_tokens") or 0) for r in records]
    total_tokens_all = [int(r.get("total_tokens") or 0) for r in records]

    avg_prompt_per_query = float(np.mean(prompt_tokens_all)) if prompt_tokens_all else 0.0
    avg_completion_per_query = float(np.mean(completion_tokens_all)) if completion_tokens_all else 0.0
    avg_total_per_query = float(np.mean(total_tokens_all)) if total_tokens_all else 0.0

    avg_prompt_per_review = avg_prompt_per_query * rules_per_contract
    avg_completion_per_review = avg_completion_per_query * rules_per_contract
    avg_total_per_review = avg_total_per_query * rules_per_contract

    avg_cost_per_review_usd = (
        (avg_prompt_per_review / 1_000_000.0) * input_cost_per_1m
        + (avg_completion_per_review / 1_000_000.0) * output_cost_per_1m
    )

    return {
        "total_queries": len(records),
        "abstained_queries": abstained_count,
        "llm_queries": len(llm_calls),
        "abstention_rate": round(abstained_count / len(records), 4) if records else 0.0,
        "warmup_latency_ms": round(warmup_ms, 2) if warmup_ms is not None else None,
        "stage_latency_ms": {
            "retrieval": {"p50": _percentile(retrieval_ms, 50), "p95": _percentile(retrieval_ms, 95)},
            "rerank": {"p50": _percentile(rerank_ms, 50), "p95": _percentile(rerank_ms, 95)},
            "llm": {"p50": _percentile(llm_ms, 50), "p95": _percentile(llm_ms, 95)},
            "verification": {"p50": _percentile(verify_ms, 50), "p95": _percentile(verify_ms, 95)},
            "total": {"p50": _percentile(total_ms, 50), "p95": _percentile(total_ms, 95)},
        },
        "tokens_and_cost": {
            "rules_per_contract_review": rules_per_contract,
            "avg_prompt_tokens_per_query": round(avg_prompt_per_query, 1),
            "avg_completion_tokens_per_query": round(avg_completion_per_query, 1),
            "avg_total_tokens_per_query": round(avg_total_per_query, 1),
            "avg_total_tokens_per_contract_review": round(avg_total_per_review, 1),
            "pricing_assumptions_usd_per_1m": {
                "input": input_cost_per_1m,
                "output": output_cost_per_1m,
            },
            "avg_cost_per_contract_review_usd": round(avg_cost_per_review_usd, 6),
        },
    }


def run_profiling(
    *,
    qdrant_url: str | None = None,
    qdrant_path: str | None = None,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    iterations: int = 2,
    model: str | None = None,
    input_cost_per_1m: float = 0.15,
    output_cost_per_1m: float = 0.60,
    output_csv: Path = DEFAULT_OUTPUT_CSV,
    summary_json: Path = DEFAULT_SUMMARY_JSON,
) -> dict[str, Any]:
    """Run warm stage-level profiling across all playbook rules."""
    client = get_qdrant_client(url=qdrant_url, path=qdrant_path)
    try:
        playbook = load_playbook()
        llm_client = OpenAICompatibleLLMClient(model=model)
        engine = RiskAssessmentEngine(
            llm_client=llm_client,
            router=QueryRouter(playbook=playbook),
        )

        # Warmup pass so ONNX FastEmbed model loading does not skew P50/P95.
        t_warm = time.perf_counter()
        engine.assess_query(
            client=client,
            query=playbook.rules[0].query,
            rule_id=playbook.rules[0].id,
            collection_name=collection_name,
        )
        warmup_ms = (time.perf_counter() - t_warm) * 1000.0

        records: list[dict[str, Any]] = []
        playbook_wall_ms: list[float] = []
        for it in range(1, iterations + 1):
            t_pb_start = time.perf_counter()
            assessments = engine.run_playbook(
                client=client,
                collection_name=collection_name,
            )
            playbook_wall_ms.append((time.perf_counter() - t_pb_start) * 1000.0)
            for rule, res in zip(playbook.rules, assessments):
                tel = res.telemetry
                records.append(
                    {
                        "iteration": it,
                        "rule_id": rule.id,
                        "risk_level": res.risk_level,
                        "default_risk_level": rule.default_risk_level,
                        "verdict": res.verdict,
                        "abstained": res.abstained,
                        "citation_verified": res.citation_verified,
                        "top_rerank_score": res.top_rerank_score,
                        "retrieval_latency_ms": tel.retrieval_latency_ms if tel else None,
                        "rerank_latency_ms": tel.rerank_latency_ms if tel else None,
                        "llm_latency_ms": tel.llm_latency_ms if tel else None,
                        "verification_latency_ms": tel.verification_latency_ms if tel else None,
                        "total_latency_ms": tel.total_latency_ms if tel else None,
                        "prompt_tokens": tel.prompt_tokens if tel else 0,
                        "completion_tokens": tel.completion_tokens if tel else 0,
                        "total_tokens": tel.total_tokens if tel else 0,
                        "model_name": tel.model_name if tel else None,
                    }
                )

        summary = compute_profiling_summary(
            records,
            rules_per_contract=len(playbook.rules),
            input_cost_per_1m=input_cost_per_1m,
            output_cost_per_1m=output_cost_per_1m,
            warmup_ms=warmup_ms,
        )
        summary["playbook_wall_clock_ms"] = {
            "p50": _percentile(playbook_wall_ms, 50),
            "p95": _percentile(playbook_wall_ms, 95),
        }

        output_csv.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(records).to_csv(output_csv, index=False)
        summary_json.parent.mkdir(parents=True, exist_ok=True)
        summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary
    finally:
        client.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile Hybrid RAG stage latencies and token cost.")
    parser.add_argument("--qdrant-url", default=None, help="Qdrant server URL (e.g. http://localhost:6333)")
    parser.add_argument("--qdrant-path", default=None, help="Local Qdrant storage path (e.g. data/qdrant_local)")
    parser.add_argument("--collection", default=DEFAULT_COLLECTION_NAME, help="Qdrant collection name")
    parser.add_argument("--iterations", type=int, default=2, help="Number of full playbook passes")
    parser.add_argument("--model", default=None, help="Override LLM model name")
    parser.add_argument("--input-cost-per-1m", type=float, default=0.15, help="USD per 1M input tokens")
    parser.add_argument("--output-cost-per-1m", type=float, default=0.60, help="USD per 1M output tokens")
    args = parser.parse_args()

    summary = run_profiling(
        qdrant_url=args.qdrant_url,
        qdrant_path=args.qdrant_path,
        collection_name=args.collection,
        iterations=args.iterations,
        model=args.model,
        input_cost_per_1m=args.input_cost_per_1m,
        output_cost_per_1m=args.output_cost_per_1m,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
