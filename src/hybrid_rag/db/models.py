"""SQLAlchemy 2.0 ORM models for Phase 5 persistence and audit logging."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _new_uuid() -> str:
    return str(uuid.uuid4())


class Base(DeclarativeBase):
    """Declarative base for all Hybrid RAG relational tables."""


class DocumentRecord(Base):
    """Metadata and background ingestion status for uploaded contract PDFs."""

    __tablename__ = "documents"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_uuid)
    doc_id: Mapped[str] = mapped_column(String(128), unique=True, index=True, nullable=False)
    filename: Mapped[str] = mapped_column(String(512), nullable=False)
    content_type: Mapped[str | None] = mapped_column(String(128), nullable=True)
    file_size_bytes: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    storage_path: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="pending", index=True)
    page_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    chunk_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, onupdate=_utcnow
    )
    indexed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class RiskReportRecord(Base):
    """Persisted risk assessment outputs with verified citations."""

    __tablename__ = "risk_reports"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_uuid)
    doc_id: Mapped[str | None] = mapped_column(String(128), index=True, nullable=True)
    rule_id: Mapped[str | None] = mapped_column(String(128), index=True, nullable=True)
    query: Mapped[str] = mapped_column(Text, nullable=False)
    verdict: Mapped[str] = mapped_column(String(32), nullable=False)
    risk_level: Mapped[str] = mapped_column(String(16), nullable=False)
    explanation: Mapped[str] = mapped_column(Text, nullable=False)
    cited_chunk_ids: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    cited_spans: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False, default=list)
    abstained: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    abstention_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    top_rerank_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    routing_strategy: Mapped[str | None] = mapped_column(String(64), nullable=True)
    citation_verified: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    citation_verification: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)


class QueryTelemetryRecord(Base):
    """Per-query latency breakdown, reranker score distribution, and token usage."""

    __tablename__ = "query_telemetry"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_uuid)
    report_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("risk_reports.id", ondelete="SET NULL"), index=True, nullable=True
    )
    endpoint: Mapped[str] = mapped_column(String(64), nullable=False)
    doc_id: Mapped[str | None] = mapped_column(String(128), index=True, nullable=True)
    rule_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    query: Mapped[str] = mapped_column(Text, nullable=False)
    routing_strategy: Mapped[str | None] = mapped_column(String(64), nullable=True)
    total_latency_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    retrieval_latency_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    rerank_latency_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    llm_latency_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    verification_latency_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    top_rerank_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    rerank_scores: Mapped[list[float]] = mapped_column(JSON, nullable=False, default=list)
    prompt_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    completion_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    total_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    model_name: Mapped[str | None] = mapped_column(String(128), nullable=True)
    abstained: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    citation_verified: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)
