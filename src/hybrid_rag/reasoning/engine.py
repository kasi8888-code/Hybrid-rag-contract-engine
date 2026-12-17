"""LLM Reasoning Engine with strict JSON schema enforcement and grounding checks."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
import threading
import time
from pathlib import Path
from typing import Protocol

import httpx
from openai import BadRequestError, OpenAI, RateLimitError
from pydantic import ValidationError
from qdrant_client import QdrantClient

from hybrid_rag.playbook.loader import PlaybookRule, load_playbook
from hybrid_rag.playbook.router import QueryRouter, RoutingPlan
from hybrid_rag.reasoning.abstention import (
    DEFAULT_ABSTENTION_THRESHOLD,
    build_abstained_assessment,
    check_abstention,
)
from hybrid_rag.reasoning.citation_verifier import (
    DEFAULT_VERIFICATION_TOP_K,
    verify_citations,
)
from hybrid_rag.reasoning.schemas import LLMRiskOutput, QueryTelemetry, RiskAssessment
from hybrid_rag.retrieval.baseline import SearchResult
from hybrid_rag.retrieval.hybrid import hybrid_search, hybrid_search_with_trace
from hybrid_rag.retrieval.qdrant_store import DEFAULT_COLLECTION_NAME

_DEFAULT_HYBRID_SEARCH = hybrid_search

SYSTEM_PROMPT = (
    "You are a legal contract risk and NLI reasoning engine. "
    "Given retrieved contract clauses and a legal claim or risk check, determine strictly from the provided clauses whether the claim is:\n"
    "- 'Entailment': the clauses explicitly support or confirm the claim.\n"
    "- 'Contradiction': the clauses explicitly conflict with or negate the claim.\n"
    "- 'Not Mentioned': the clauses do not address the claim.\n\n"
    "Rules:\n"
    "1. Never extrapolate beyond the provided clauses.\n"
    "2. Only cite chunk_id values that appear verbatim in the provided context.\n"
    "3. For every cited chunk, include a verbatim quote in cited_spans as {chunk_id, quote}.\n"
    "4. Output strict JSON matching the schema: "
    "{verdict, risk_level ('Low'|'Medium'|'High'), explanation, cited_chunk_ids (list of strings), cited_spans (list of {chunk_id, quote})}."
)

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_GROQ_MODEL = "qwen/qwen3.8-27b"

_UNSUPPORTED_JSON_SCHEMA_ENDPOINTS: set[tuple[str | None, str]] = set()


def _extract_json_object(content: str) -> dict:
    """Parse JSON from raw model output, tolerating markdown code fences."""
    text = content.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3:
            text = "\n".join(lines[1:-1]).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        text = text[start : end + 1]
    return json.loads(text)


def _load_dotenv_if_present(dotenv_path: Path | None = None) -> None:
    """Populate os.environ from .env without overriding already-set variables."""
    path = dotenv_path or (Path.cwd() / ".env")
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


class LLMReasoningClient(Protocol):
    """Protocol for pluggable LLM reasoning backends."""

    def analyze(
        self,
        query: str,
        chunks: list[SearchResult],
        rule: PlaybookRule | None = None,
    ) -> LLMRiskOutput: ...


def format_evidence_prompt(
    query: str,
    chunks: list[SearchResult],
    rule: PlaybookRule | None = None,
) -> str:
    """Format retrieved chunks and claim/rule into a grounded user prompt."""
    context_lines = []
    for chunk in chunks:
        context_lines.append(
            f"[{chunk.chunk_id}] (section={chunk.section_title!r}, page={chunk.page_num}, score={chunk.score:.4f}):\n{chunk.text}"
        )
    context_block = "\n\n".join(context_lines)

    rule_header = ""
    if rule is not None:
        rule_header = (
            f"Playbook Rule: {rule.name} ({rule.id})\n"
            f"Rule Description: {rule.description}\n"
            f"Default Risk Level if Triggered: {rule.default_risk_level}\n\n"
        )

    return (
        f"{rule_header}"
        f"Claim / Query to Evaluate:\n{query}\n\n"
        f"Retrieved Contract Clauses:\n{context_block}"
    )


class OpenAICompatibleLLMClient:
    """Fast API-based LLM client supporting OpenAI, OpenRouter, or Groq with strict JSON output."""

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float = 0.0,
        timeout: float = 30.0,
    ) -> None:
        _load_dotenv_if_present()
        openai_key = os.getenv("OPENAI_API_KEY")
        openrouter_key = os.getenv("OPENROUTER_API_KEY")
        groq_key = os.getenv("GROQ_API_KEY")

        resolved_key = api_key or openai_key or openrouter_key or groq_key
        if not resolved_key:
            raise ValueError(
                "Missing API key. Set OPENAI_API_KEY, OPENROUTER_API_KEY, or GROQ_API_KEY."
            )

        resolved_base_url = base_url or os.getenv("LLM_BASE_URL")
        if not resolved_base_url and not api_key:
            if not openai_key and openrouter_key:
                resolved_base_url = OPENROUTER_BASE_URL
            elif not openai_key and not openrouter_key and groq_key:
                resolved_base_url = GROQ_BASE_URL

        is_groq = (
            resolved_base_url is not None and "groq.com" in resolved_base_url.lower()
        ) or (
            api_key is None and not openai_key and not openrouter_key and bool(groq_key)
        )
        resolved_model = (
            model
            or os.getenv("LLM_MODEL")
            or (DEFAULT_GROQ_MODEL if is_groq else DEFAULT_OPENAI_MODEL)
        )

        self.model = resolved_model
        self.base_url = resolved_base_url
        self.temperature = temperature
        self._usage_tls = threading.local()
        self.client = OpenAI(
            api_key=resolved_key,
            base_url=resolved_base_url,
            http_client=httpx.Client(timeout=timeout),
        )

    @property
    def last_usage(self) -> dict[str, int] | None:
        return getattr(self._usage_tls, "last_usage", None)

    @last_usage.setter
    def last_usage(self, value: dict[str, int] | None) -> None:
        self._usage_tls.last_usage = value

    def analyze(
        self,
        query: str,
        chunks: list[SearchResult],
        rule: PlaybookRule | None = None,
    ) -> LLMRiskOutput:
        user_prompt = format_evidence_prompt(query=query, chunks=chunks, rule=rule)
        schema = LLMRiskOutput.model_json_schema()
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        self.last_usage = None
        content = self._call_with_json_fallback(messages=messages, schema=schema)
        try:
            return LLMRiskOutput.model_validate(_extract_json_object(content))
        except (ValidationError, json.JSONDecodeError) as exc:
            retry_messages = [
                *messages,
                {"role": "assistant", "content": content},
                {
                    "role": "user",
                    "content": (
                        f"Your previous JSON output failed schema validation ({exc}). "
                        "Return ONLY valid JSON matching: "
                        "{verdict ('Entailment'|'Contradiction'|'Not Mentioned'), "
                        "risk_level ('Low'|'Medium'|'High'), explanation, cited_chunk_ids, cited_spans}."
                    ),
                },
            ]
            retry_content = self._call_with_json_fallback(messages=retry_messages, schema=schema)
            return LLMRiskOutput.model_validate(_extract_json_object(retry_content))

    def _record_usage(self, response) -> None:
        usage = getattr(response, "usage", None)
        if usage is None:
            return
        self.last_usage = {
            "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
            "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
            "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
        }

    def _create_completion(self, **kwargs):
        """Call chat.completions.create with bounded retry/backoff on 429 RateLimitError."""
        max_attempts = 4
        for attempt in range(max_attempts):
            try:
                return self.client.chat.completions.create(**kwargs)
            except RateLimitError:
                if attempt == max_attempts - 1:
                    raise
                time.sleep(min(20.0, 5.0 * (attempt + 1)))

    def _call_with_json_fallback(
        self,
        messages: list[dict[str, str]],
        schema: dict,
    ) -> str:
        """Try strict json_schema (unless cached unsupported), then json_object, then plain JSON."""
        endpoint_key = (self.base_url, self.model)
        if endpoint_key not in _UNSUPPORTED_JSON_SCHEMA_ENDPOINTS:
            try:
                response = self._create_completion(
                    model=self.model,
                    temperature=self.temperature,
                    messages=messages,
                    response_format={
                        "type": "json_schema",
                        "json_schema": {
                            "name": "risk_assessment_output",
                            "strict": True,
                            "schema": schema,
                        },
                    },
                )
                self._record_usage(response)
                return response.choices[0].message.content or "{}"
            except BadRequestError:
                _UNSUPPORTED_JSON_SCHEMA_ENDPOINTS.add(endpoint_key)

        for _ in range(2):
            try:
                response = self._create_completion(
                    model=self.model,
                    temperature=self.temperature,
                    messages=messages,
                    response_format={"type": "json_object"},
                )
                self._record_usage(response)
                return response.choices[0].message.content or "{}"
            except BadRequestError:
                continue

        response = self._create_completion(
            model=self.model,
            temperature=self.temperature,
            messages=messages,
        )
        self._record_usage(response)
        return response.choices[0].message.content or "{}"

    def stream_chat(
        self,
        *,
        query: str,
        chunks: list[SearchResult],
        history: list[dict[str, str]] | None = None,
    ):
        """Yield streamed response text deltas grounded in numbered retrieved chunks [1..N]."""
        context_blocks = []
        for idx, chunk in enumerate(chunks, start=1):
            context_blocks.append(
                f"[{idx}] (doc_id={chunk.doc_id}, section={chunk.section_title!r}, page={chunk.page_num}, score={chunk.score:.4f}):\n{chunk.text}"
            )
        evidence_text = "\n\n".join(context_blocks)
        chat_system_prompt = (
            "You are a precision document research assistant for Hybrid RAG. "
            "Answer the user's question clearly, accurately, and concisely using ONLY the numbered retrieved sources below. "
            "Whenever you state a fact, clause, obligation, or figure from a source, attach its inline numbered citation "
            "immediately after the claim using square brackets such as [1] or [1][2]. "
            "Only cite numbers between 1 and the number of provided sources. "
            "If the retrieved sources do not contain enough evidence to answer, state clearly what is missing without fabricating details."
        )
        messages: list[dict[str, str]] = [{"role": "system", "content": chat_system_prompt}]
        if history:
            for item in history[-6:]:
                role = item.get("role")
                content = item.get("content")
                if role in ("user", "assistant") and content:
                    messages.append({"role": role, "content": content})
        messages.append(
            {
                "role": "user",
                "content": f"Question:\n{query}\n\nRetrieved Sources:\n{evidence_text}",
            }
        )

        stream = self._create_completion(
            model=self.model,
            temperature=self.temperature,
            messages=messages,
            stream=True,
        )
        for chunk_event in stream:
            choices = getattr(chunk_event, "choices", None) or []
            if not choices:
                continue
            delta = getattr(choices[0], "delta", None)
            text = getattr(delta, "content", None) if delta is not None else None
            if text:
                yield text


class RiskAssessmentEngine:
    """End-to-end Phase 4 Risk Assessment & Contradiction Engine."""

    def __init__(
        self,
        llm_client: LLMReasoningClient | None = None,
        router: QueryRouter | None = None,
        abstention_threshold: float = DEFAULT_ABSTENTION_THRESHOLD,
        verification_top_k: int = DEFAULT_VERIFICATION_TOP_K,
    ) -> None:
        self.llm_client = llm_client
        self.router = router or QueryRouter(playbook=load_playbook())
        self.abstention_threshold = abstention_threshold
        self.verification_top_k = verification_top_k

    def assess_from_chunks(
        self,
        query: str,
        chunks: list[SearchResult],
        rule: PlaybookRule | None = None,
        routing_plan: RoutingPlan | None = None,
        retrieval_latency_ms: float | None = None,
        rerank_latency_ms: float | None = None,
    ) -> RiskAssessment:
        """Apply pre-generation abstention gate and, if passed, run strict JSON LLM reasoning."""
        t_start = time.perf_counter()
        rule_id = rule.id if rule is not None else (routing_plan.rule_id if routing_plan else None)
        strategy = routing_plan.strategy if routing_plan else None
        resolved_rule = rule or (
            self.router.playbook.get_rule(rule_id)
            if (rule_id and self.router.playbook)
            else None
        )
        threshold = (
            resolved_rule.abstention_threshold
            if (resolved_rule is not None and resolved_rule.abstention_threshold is not None)
            else self.abstention_threshold
        )
        rerank_scores = [float(c.score) for c in chunks[: self.verification_top_k]]

        decision = check_abstention(chunks, threshold=threshold)
        if decision.should_abstain:
            assessment = build_abstained_assessment(
                decision=decision,
                rule_id=rule_id,
                routing_strategy=strategy,
            )
            total_ms = (
                (time.perf_counter() - t_start) * 1000.0
                + (retrieval_latency_ms or 0.0)
                + (rerank_latency_ms or 0.0)
            )
            assessment.telemetry = QueryTelemetry(
                retrieval_latency_ms=round(retrieval_latency_ms, 2) if retrieval_latency_ms is not None else None,
                rerank_latency_ms=round(rerank_latency_ms, 2) if rerank_latency_ms is not None else None,
                total_latency_ms=round(total_ms, 2),
                rerank_scores=rerank_scores,
                model_name=getattr(self.llm_client, "model", None),
            )
            return assessment

        if self.llm_client is None:
            raise RuntimeError(
                "Evidence passed the abstention gate, but no llm_client is configured."
            )

        t_llm_start = time.perf_counter()
        llm_output = self.llm_client.analyze(query=query, chunks=chunks, rule=rule)
        llm_latency_ms = (time.perf_counter() - t_llm_start) * 1000.0

        t_verify_start = time.perf_counter()
        verification = verify_citations(
            llm_output=llm_output,
            retrieved_chunks=chunks,
            top_k=self.verification_top_k,
        )
        verification_latency_ms = (time.perf_counter() - t_verify_start) * 1000.0

        usage = getattr(self.llm_client, "last_usage", None) or {}
        total_ms = (
            (time.perf_counter() - t_start) * 1000.0
            + (retrieval_latency_ms or 0.0)
            + (rerank_latency_ms or 0.0)
        )

        return RiskAssessment(
            verdict=llm_output.verdict,
            risk_level=llm_output.risk_level,
            explanation=llm_output.explanation,
            cited_chunk_ids=verification.verified_chunk_ids,
            cited_spans=verification.verified_spans,
            abstained=False,
            abstention_reason=None,
            top_rerank_score=decision.top_score,
            rule_id=rule_id,
            routing_strategy=strategy,
            citation_verified=verification.is_verified,
            citation_verification=verification,
            telemetry=QueryTelemetry(
                retrieval_latency_ms=round(retrieval_latency_ms, 2) if retrieval_latency_ms is not None else None,
                rerank_latency_ms=round(rerank_latency_ms, 2) if rerank_latency_ms is not None else None,
                llm_latency_ms=round(llm_latency_ms, 2),
                verification_latency_ms=round(verification_latency_ms, 2),
                total_latency_ms=round(total_ms, 2),
                rerank_scores=rerank_scores,
                prompt_tokens=usage.get("prompt_tokens"),
                completion_tokens=usage.get("completion_tokens"),
                total_tokens=usage.get("total_tokens"),
                model_name=getattr(self.llm_client, "model", None),
            ),
        )

    def assess_query(
        self,
        client: QdrantClient,
        query: str,
        doc_id: str | None = None,
        rule_id: str | None = None,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        use_section_filter: bool = False,
        retrieve_k: int = 25,
        fusion_k: int = 12,
        rerank_k: int = 5,
    ) -> RiskAssessment:
        """Route a query, run weighted hybrid search + rerank, gate, and reason."""
        rule, plan, chunks, retrieval_latency_ms, rerank_latency_ms = self._retrieve_for_query(
            client=client,
            query=query,
            doc_id=doc_id,
            rule_id=rule_id,
            collection_name=collection_name,
            use_section_filter=use_section_filter,
            retrieve_k=retrieve_k,
            fusion_k=fusion_k,
            rerank_k=rerank_k,
        )
        return self.assess_from_chunks(
            query=plan.query,
            chunks=chunks,
            rule=rule,
            routing_plan=plan,
            retrieval_latency_ms=retrieval_latency_ms,
            rerank_latency_ms=rerank_latency_ms,
        )

    def _retrieve_for_query(
        self,
        *,
        client: QdrantClient,
        query: str,
        doc_id: str | None = None,
        rule_id: str | None = None,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        use_section_filter: bool = False,
        retrieve_k: int = 25,
        fusion_k: int = 12,
        rerank_k: int = 5,
    ) -> tuple[PlaybookRule | None, RoutingPlan, list[SearchResult], float, float | None]:
        """Route a query and run hybrid retrieval + Cross-Encoder reranking."""
        plan = self.router.route_query(
            query=query,
            doc_id=doc_id,
            rule_id=rule_id,
            use_section_filter=use_section_filter,
        )
        rule = (
            self.router.playbook.get_rule(plan.rule_id)
            if (plan.rule_id and self.router.playbook)
            else None
        )
        if hybrid_search is _DEFAULT_HYBRID_SEARCH:
            trace = hybrid_search_with_trace(
                client=client,
                query=plan.query,
                retrieve_k=retrieve_k,
                fusion_k=fusion_k,
                rerank_k=rerank_k,
                doc_id=plan.doc_id,
                section_titles=plan.section_titles,
                dense_weight=plan.dense_weight,
                bm25_weight=plan.bm25_weight,
                collection_name=collection_name,
            )
            return rule, plan, trace.reranked_top5, trace.retrieval_latency_ms, trace.rerank_latency_ms

        t_ret_start = time.perf_counter()
        chunks = hybrid_search(
            client=client,
            query=plan.query,
            retrieve_k=retrieve_k,
            fusion_k=fusion_k,
            rerank_k=rerank_k,
            doc_id=plan.doc_id,
            section_titles=plan.section_titles,
            dense_weight=plan.dense_weight,
            bm25_weight=plan.bm25_weight,
            collection_name=collection_name,
            use_reranker=True,
        )
        retrieval_latency_ms = (time.perf_counter() - t_ret_start) * 1000.0
        return rule, plan, chunks, retrieval_latency_ms, None

    def run_playbook(
        self,
        client: QdrantClient,
        doc_id: str | None = None,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        use_section_filter: bool = False,
        max_concurrency: int = 2,
    ) -> list[RiskAssessment]:
        """Run every rule in the Risk Playbook, parallelizing LLM reasoning calls."""
        if not self.router.playbook:
            return []
        rules = self.router.playbook.rules
        if not rules:
            return []

        if max_concurrency <= 1 or len(rules) == 1:
            return [
                self.assess_query(
                    client=client,
                    query=rule.query,
                    doc_id=doc_id,
                    rule_id=rule.id,
                    collection_name=collection_name,
                    use_section_filter=use_section_filter,
                )
                for rule in rules
            ]

        # Retrieve + rerank sequentially (safe for both local file-locked and remote Qdrant),
        # then fan out I/O-bound LLM calls concurrently while preserving rule order.
        retrieved = [
            self._retrieve_for_query(
                client=client,
                query=rule.query,
                doc_id=doc_id,
                rule_id=rule.id,
                collection_name=collection_name,
                use_section_filter=use_section_filter,
            )
            for rule in rules
        ]

        workers = min(max_concurrency, len(retrieved))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(
                    self.assess_from_chunks,
                    query=plan.query,
                    chunks=chunks,
                    rule=rule,
                    routing_plan=plan,
                    retrieval_latency_ms=retrieval_ms,
                    rerank_latency_ms=rerank_ms,
                )
                for rule, plan, chunks, retrieval_ms, rerank_ms in retrieved
            ]
            return [f.result() for f in futures]
