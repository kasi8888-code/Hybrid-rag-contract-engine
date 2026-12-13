"""Playbook loading and validation for Phase 4 legal risk checks."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator

DEFAULT_PLAYBOOK_PATH = Path(__file__).resolve().parent / "rules.yaml"

RiskLevel = Literal["Low", "Medium", "High"]


class PlaybookRule(BaseModel):
    """Single structured legal risk check in the Risk Playbook."""

    id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)
    query: str = Field(..., min_length=1)
    default_risk_level: RiskLevel = "Medium"
    section_keywords: list[str] = Field(default_factory=list)
    dense_weight: float = Field(default=0.5, ge=0.0, le=1.0)
    bm25_weight: float = Field(default=0.5, ge=0.0, le=1.0)
    abstention_threshold: float | None = None

    @model_validator(mode="after")
    def _validate_weights(self) -> PlaybookRule:
        if self.dense_weight + self.bm25_weight <= 0.0:
            raise ValueError("dense_weight + bm25_weight must be > 0")
        return self


class RiskPlaybook(BaseModel):
    """Collection of structured legal risk rules."""

    version: str = "1.0"
    name: str = "default_playbook"
    description: str = ""
    rules: list[PlaybookRule] = Field(default_factory=list)

    def get_rule(self, rule_id: str) -> PlaybookRule | None:
        """Look up a rule by ID."""
        for rule in self.rules:
            if rule.id == rule_id:
                return rule
        return None


def load_playbook(path: Path | str | None = None) -> RiskPlaybook:
    """Load and validate a YAML Risk Playbook from disk."""
    target = Path(path) if path is not None else DEFAULT_PLAYBOOK_PATH
    with target.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return RiskPlaybook.model_validate(raw)
