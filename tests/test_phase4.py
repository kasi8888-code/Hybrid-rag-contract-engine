"""Unit tests for Phase 4: Playbook, Router, Abstention Gate, Reasoning Engine, and ContractNLI Eval."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from hybrid_rag.api.app import app
from hybrid_rag.evaluation.contract_nli_eval import (
    calibrate_abstention_threshold,
    compute_nli_metrics,
    load_contract_nli_split,
)
from hybrid_rag.playbook import QueryRouter, load_playbook
from hybrid_rag.reasoning import (
    LLMRiskOutput,
    OpenAICompatibleLLMClient,
    RiskAssessmentEngine,
    check_abstention,
)
from hybrid_rag.retrieval.baseline import SearchResult
from hybrid_rag.retrieval.hybrid import reciprocal_rank_fusion


def _make_chunk(chunk_id: str, score: float, text: str = "Sample clause.") -> SearchResult:
    return SearchResult(
        chunk_id=chunk_id,
        doc_id="contract-1",
        section_title="Liability",
        page_num=1,
        text=text,
        score=score,
    )


def test_load_default_playbook() -> None:
    playbook = load_playbook()
    assert 5 <= len(playbook.rules) <= 8
    rule = playbook.get_rule("uncapped_liability")
    assert rule is not None
    assert rule.default_risk_level == "High"
    assert rule.dense_weight + rule.bm25_weight > 0


def test_query_router_classification_and_rule_matching() -> None:
    playbook = load_playbook()
    router = QueryRouter(playbook=playbook)

    # Explicit rule_id
    plan_rule = router.route_query("anything", doc_id="doc-9", rule_id="auto_renewal_trap")
    assert plan_rule.strategy == "playbook_rule"
    assert plan_rule.rule_id == "auto_renewal_trap"
    assert plan_rule.doc_id == "doc-9"
    assert plan_rule.bm25_weight > plan_rule.dense_weight

    # Lexical cues (exact days + indemnify)
    plan_lex = router.route_query("Must provide 30 days written notice to indemnify")
    assert plan_lex.strategy == "lexical_heavy"
    assert plan_lex.bm25_weight == pytest.approx(0.7)

    # Semantic cues
    plan_sem = router.route_query("Who owns the intellectual property and what are the obligations?")
    assert plan_sem.strategy == "semantic_heavy"
    assert plan_sem.dense_weight == pytest.approx(0.7)

    # Balanced fallback
    plan_bal = router.route_query("Force majeure clause")
    assert plan_bal.strategy == "balanced"
    assert plan_bal.dense_weight == pytest.approx(0.5)


def test_weighted_rrf_changes_order() -> None:
    dense = [_make_chunk("d1", 0.9), _make_chunk("shared", 0.8)]
    bm25 = [_make_chunk("b1", 12.0), _make_chunk("shared", 10.0)]

    bm25_heavy = reciprocal_rank_fusion(
        dense, bm25, k=60, top_k=5, dense_weight=0.2, bm25_weight=0.8
    )
    assert bm25_heavy[0].chunk_id == "shared"
    assert bm25_heavy[1].chunk_id == "b1"


def test_abstention_gate_skips_llm_when_below_tau() -> None:
    class ExplodingLLM:
        def analyze(self, query, chunks, rule=None):
            raise AssertionError("LLM should NOT be called when abstaining!")

    engine = RiskAssessmentEngine(llm_client=ExplodingLLM(), abstention_threshold=0.5)
    low_chunks = [_make_chunk("c1", score=0.25), _make_chunk("c2", score=0.10)]

    decision = check_abstention(low_chunks, threshold=0.5)
    assert decision.should_abstain is True

    result = engine.assess_from_chunks("Does this mention GDPR?", low_chunks)
    assert result.abstained is True
    assert result.verdict == "Not Mentioned"
    assert result.explanation == "Insufficient Evidence"
    assert result.cited_chunk_ids == []


def test_reasoning_engine_enforces_grounded_citations() -> None:
    class FakeLLM:
        def analyze(self, query, chunks, rule=None):
            return LLMRiskOutput(
                verdict="Contradiction",
                risk_level="High",
                explanation="Clause states liability is unlimited.",
                cited_chunk_ids=["c1", "hallucinated_id"],
            )

    engine = RiskAssessmentEngine(llm_client=FakeLLM(), abstention_threshold=0.5)
    chunks = [_make_chunk("c1", score=0.92, text="Liability shall be unlimited.")]

    result = engine.assess_from_chunks("Liability is capped at fees paid.", chunks)
    assert result.abstained is False
    assert result.verdict == "Contradiction"
    assert result.risk_level == "High"
    assert result.cited_chunk_ids == ["c1"]


def test_compute_nli_metrics_and_threshold_calibration() -> None:
    y_true = [
        "Entailment",
        "Contradiction",
        "Not Mentioned",
        "Not Mentioned",
        "Entailment",
    ]
    y_pred = [
        "Entailment",
        "Contradiction",
        "Not Mentioned",
        "Entailment",  # false positive / hallucination
        "Entailment",
    ]
    abstained = [False, False, True, False, False]

    report = compute_nli_metrics(y_true=y_true, y_pred=y_pred, abstained=abstained)
    assert report.accuracy == pytest.approx(0.8)
    assert report.false_positive_rate == pytest.approx(0.5)
    assert report.abstention_rate == pytest.approx(0.2)
    assert report.abstention_precision == pytest.approx(1.0)
    assert report.abstention_recall == pytest.approx(0.5)
    assert len(report.confusion_matrix) == 3

    cal = calibrate_abstention_threshold(
        top_scores=[0.9, 0.85, -0.4, -0.1, 0.7],
        y_true=y_true,
    )
    assert -0.1 < cal.best_threshold <= 0.7
    assert cal.best_f1 == pytest.approx(1.0)


def test_fastapi_assess_and_playbook_endpoints(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeQdrant:
        def collection_exists(self, name: str) -> bool:
            return True

    class FakeLLM:
        def analyze(self, query, chunks, rule=None):
            return LLMRiskOutput(
                verdict="Entailment",
                risk_level="Low",
                explanation="Clause confirms notice period.",
                cited_chunk_ids=["c1"],
            )

    monkeypatch.setattr("hybrid_rag.api.app.get_qdrant_client", lambda: FakeQdrant())
    monkeypatch.setattr(
        "hybrid_rag.reasoning.engine.hybrid_search",
        lambda **kwargs: [_make_chunk("c1", score=0.88)],
    )
    monkeypatch.setattr(
        "hybrid_rag.api.app._build_engine",
        lambda model, abstention_threshold: RiskAssessmentEngine(
            llm_client=FakeLLM(),
            abstention_threshold=abstention_threshold,
        ),
    )

    client = TestClient(app)
    resp = client.post("/assess", json={"query": "30 days written notice", "doc_id": "doc-1"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["verdict"] == "Entailment"
    assert body["cited_chunk_ids"] == ["c1"]

    pb_resp = client.post("/playbook/run", json={"doc_id": "doc-1"})
    assert pb_resp.status_code == 200
    assert len(pb_resp.json()) == 7


def test_load_contract_nli_split_if_present() -> None:
    local_dir = Path(r"d:\Projects\hybrid rag\data\raw\contract_nli")
    if not local_dir.exists():
        pytest.skip("ContractNLI dataset not found on disk.")
    examples = load_contract_nli_split(dataset_dir=local_dir, split="dev", limit=5)
    assert len(examples) == 5
    assert all(ex.gold_label in {"Entailment", "Contradiction", "Not Mentioned"} for ex in examples)


def test_llm_client_defaults_to_groq_model_when_groq_key_set(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("hybrid_rag.reasoning.engine._load_dotenv_if_present", lambda *a, **kw: None)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_key")

    client = OpenAICompatibleLLMClient()
    assert client.model == "qwen/qwen3.8-27b"
    assert client.base_url == "https://api.groq.com/openai/v1"


def test_llm_client_respects_llm_model_env_and_openai_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("hybrid_rag.reasoning.engine._load_dotenv_if_present", lambda *a, **kw: None)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk_test_key")

    openai_client = OpenAICompatibleLLMClient()
    assert openai_client.model == "gpt-4o-mini"
    assert openai_client.base_url is None

    monkeypatch.setenv("LLM_MODEL", "llama-3.1-8b-instant")
    override_client = OpenAICompatibleLLMClient()
    assert override_client.model == "llama-3.1-8b-instant"


def test_per_rule_abstention_threshold_override() -> None:
    class FakeLLM:
        def analyze(self, query, chunks, rule=None):
            return LLMRiskOutput(
                verdict="Entailment",
                risk_level="High",
                explanation="Liability is uncapped.",
                cited_chunk_ids=["c1"],
            )

    playbook = load_playbook()
    high_rule = playbook.get_rule("uncapped_liability")
    assert high_rule is not None
    assert high_rule.abstention_threshold == -1.5

    # Global threshold is 0.0, but rule threshold (-1.5) allows score -1.0 through
    engine = RiskAssessmentEngine(llm_client=FakeLLM(), abstention_threshold=0.0)
    borderline_chunks = [_make_chunk("c1", score=-1.0, text="Liability is uncapped.")]

    result = engine.assess_from_chunks("Uncapped liability?", borderline_chunks, rule=high_rule)
    assert result.abstained is False
    assert result.verdict == "Entailment"

    # Without rule override, global threshold 0.0 abstains on score -1.0
    abstained_result = engine.assess_from_chunks("Uncapped liability?", borderline_chunks)
    assert abstained_result.abstained is True
