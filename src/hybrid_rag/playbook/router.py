"""Lightweight Query Classifier / Router for Phase 4."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

from hybrid_rag.playbook.loader import PlaybookRule, RiskPlaybook

RoutingStrategy = Literal["playbook_rule", "lexical_heavy", "semantic_heavy", "balanced"]

# Patterns that strongly favor exact lexical / BM25 matching
_LEXICAL_CUE_RE = re.compile(
    r'(\".+?\"|\b\d+\s*(?:days?|hours?|months?|years?|%)\b|\$\s*\d+|'
    r'\b(?:section|clause|article)\s+\d+|\b(?:indemnify|evergreen|shall not|governing law)\b)',
    re.IGNORECASE,
)

# Patterns that favor broader semantic matching
_SEMANTIC_CUE_RE = re.compile(
    r'\b(?:who owns|what are the risks|obligations|implications|summary|purpose|scope|rights)\b',
    re.IGNORECASE,
)


class RoutingPlan(BaseModel):
    """Retrieval routing configuration produced for a rule or user query."""

    query: str
    rule_id: str | None = None
    doc_id: str | None = None
    section_titles: list[str] | None = None
    dense_weight: float = Field(default=0.5, ge=0.0, le=1.0)
    bm25_weight: float = Field(default=0.5, ge=0.0, le=1.0)
    strategy: RoutingStrategy = "balanced"
    rationale: str = ""


class QueryRouter:
    """Routes playbook rules and ad-hoc queries to metadata filters and hybrid weights."""

    def __init__(self, playbook: RiskPlaybook | None = None) -> None:
        self.playbook = playbook

    def route_rule(
        self,
        rule: PlaybookRule,
        doc_id: str | None = None,
        use_section_filter: bool = False,
    ) -> RoutingPlan:
        """Build a routing plan directly from a Risk Playbook rule."""
        section_titles = list(rule.section_keywords) if (use_section_filter and rule.section_keywords) else None
        return RoutingPlan(
            query=rule.query,
            rule_id=rule.id,
            doc_id=doc_id,
            section_titles=section_titles,
            dense_weight=rule.dense_weight,
            bm25_weight=rule.bm25_weight,
            strategy="playbook_rule",
            rationale=f"Matched playbook rule '{rule.id}' ({rule.name}).",
        )

    def route_query(
        self,
        query: str,
        doc_id: str | None = None,
        rule_id: str | None = None,
        use_section_filter: bool = False,
    ) -> RoutingPlan:
        """Classify an ad-hoc query (or explicit rule_id) into weights and metadata filters."""
        if rule_id and self.playbook:
            rule = self.playbook.get_rule(rule_id)
            if rule is not None:
                return self.route_rule(rule, doc_id=doc_id, use_section_filter=use_section_filter)

        # Check if query matches a playbook rule via section/keyword overlap
        if self.playbook:
            q_lower = query.lower()
            for rule in self.playbook.rules:
                if rule.id.replace("_", " ") in q_lower or rule.name.lower() in q_lower:
                    return self.route_rule(rule, doc_id=doc_id, use_section_filter=use_section_filter)

        lexical_hits = len(_LEXICAL_CUE_RE.findall(query))
        semantic_hits = len(_SEMANTIC_CUE_RE.findall(query))

        if lexical_hits > semantic_hits:
            return RoutingPlan(
                query=query,
                doc_id=doc_id,
                dense_weight=0.3,
                bm25_weight=0.7,
                strategy="lexical_heavy",
                rationale="Detected exact legal/numeric cues; prioritizing BM25 lexical search.",
            )
        if semantic_hits > lexical_hits:
            return RoutingPlan(
                query=query,
                doc_id=doc_id,
                dense_weight=0.7,
                bm25_weight=0.3,
                strategy="semantic_heavy",
                rationale="Detected conceptual/broad intent; prioritizing dense semantic search.",
            )
        return RoutingPlan(
            query=query,
            doc_id=doc_id,
            dense_weight=0.5,
            bm25_weight=0.5,
            strategy="balanced",
            rationale="No strong lexical or semantic skew detected; using balanced 50/50 weights.",
        )
