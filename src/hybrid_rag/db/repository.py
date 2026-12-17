"""Database repository helpers for documents, risk reports, and query telemetry."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from hybrid_rag.db.models import DocumentRecord, QueryTelemetryRecord, RiskReportRecord
from hybrid_rag.reasoning.schemas import RiskAssessment


def create_document_record(
    db: Session,
    *,
    doc_id: str,
    filename: str,
    file_size_bytes: int,
    storage_path: str,
    content_type: str | None = "application/pdf",
) -> DocumentRecord:
    """Insert a new pending document metadata record."""
    record = DocumentRecord(
        doc_id=doc_id,
        filename=filename,
        content_type=content_type,
        file_size_bytes=file_size_bytes,
        storage_path=storage_path,
        status="pending",
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


def update_document_status(
    db: Session,
    doc_id: str,
    *,
    status: str,
    page_count: int | None = None,
    chunk_count: int | None = None,
    error_message: str | None = None,
) -> DocumentRecord | None:
    """Update ingestion status and counts for an uploaded document."""
    record = db.scalar(select(DocumentRecord).where(DocumentRecord.doc_id == doc_id))
    if record is None:
        return None
    record.status = status
    if page_count is not None:
        record.page_count = page_count
    if chunk_count is not None:
        record.chunk_count = chunk_count
    record.error_message = error_message
    if status == "indexed":
        record.indexed_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(record)
    return record


def get_document_by_doc_id(db: Session, doc_id: str) -> DocumentRecord | None:
    """Fetch a single document metadata record by doc_id."""
    return db.scalar(select(DocumentRecord).where(DocumentRecord.doc_id == doc_id))


def list_documents(db: Session, limit: int = 50) -> list[DocumentRecord]:
    """List uploaded documents ordered by most recent first."""
    stmt = select(DocumentRecord).order_by(DocumentRecord.created_at.desc()).limit(limit)
    return list(db.scalars(stmt).all())


def delete_document_record(db: Session, doc_id: str) -> str | None:
    """Delete a document record by doc_id and return its storage_path if found, else None."""
    record = db.scalar(select(DocumentRecord).where(DocumentRecord.doc_id == doc_id))
    if record is None:
        return None
    storage_path = record.storage_path or ""
    db.delete(record)
    db.commit()
    return storage_path


def mark_stale_documents_failed(db: Session) -> int:
    """Mark leftover pending/processing records as failed after a server restart."""
    stmt = select(DocumentRecord).where(DocumentRecord.status.in_(["pending", "processing"]))
    stale = list(db.scalars(stmt).all())
    if not stale:
        return 0
    for record in stale:
        record.status = "failed"
        record.error_message = "Interrupted by server restart. Delete or re-upload this document."
    db.commit()
    return len(stale)


def save_risk_report_and_telemetry(
    db: Session,
    *,
    endpoint: str,
    query: str,
    doc_id: str | None,
    assessment: RiskAssessment,
) -> tuple[RiskReportRecord, QueryTelemetryRecord]:
    """Persist a RiskAssessment and its associated QueryTelemetryRecord."""
    verification_dict = (
        assessment.citation_verification.model_dump()
        if assessment.citation_verification is not None
        else None
    )
    report = RiskReportRecord(
        doc_id=doc_id,
        rule_id=assessment.rule_id,
        query=query,
        verdict=assessment.verdict,
        risk_level=assessment.risk_level,
        explanation=assessment.explanation,
        cited_chunk_ids=list(assessment.cited_chunk_ids),
        cited_spans=[span.model_dump() for span in assessment.cited_spans],
        abstained=assessment.abstained,
        abstention_reason=assessment.abstention_reason,
        top_rerank_score=assessment.top_rerank_score,
        routing_strategy=assessment.routing_strategy,
        citation_verified=assessment.citation_verified,
        citation_verification=verification_dict,
    )
    db.add(report)
    db.flush()

    tel = assessment.telemetry
    telemetry = QueryTelemetryRecord(
        report_id=report.id,
        endpoint=endpoint,
        doc_id=doc_id,
        rule_id=assessment.rule_id,
        query=query,
        routing_strategy=assessment.routing_strategy,
        total_latency_ms=tel.total_latency_ms if tel else 0.0,
        retrieval_latency_ms=tel.retrieval_latency_ms if tel else None,
        rerank_latency_ms=tel.rerank_latency_ms if tel else None,
        llm_latency_ms=tel.llm_latency_ms if tel else None,
        verification_latency_ms=tel.verification_latency_ms if tel else None,
        top_rerank_score=assessment.top_rerank_score,
        rerank_scores=list(tel.rerank_scores) if tel else [],
        prompt_tokens=tel.prompt_tokens if tel else None,
        completion_tokens=tel.completion_tokens if tel else None,
        total_tokens=tel.total_tokens if tel else None,
        model_name=tel.model_name if tel else None,
        abstained=assessment.abstained,
        citation_verified=assessment.citation_verified,
    )
    db.add(telemetry)
    db.commit()
    db.refresh(report)
    db.refresh(telemetry)
    return report, telemetry


def list_risk_reports(
    db: Session,
    *,
    doc_id: str | None = None,
    limit: int = 50,
) -> list[RiskReportRecord]:
    """List persisted risk reports, optionally filtered by doc_id."""
    stmt = select(RiskReportRecord).order_by(RiskReportRecord.created_at.desc()).limit(limit)
    if doc_id is not None:
        stmt = (
            select(RiskReportRecord)
            .where(RiskReportRecord.doc_id == doc_id)
            .order_by(RiskReportRecord.created_at.desc())
            .limit(limit)
        )
    return list(db.scalars(stmt).all())


def list_telemetry(
    db: Session,
    *,
    doc_id: str | None = None,
    limit: int = 50,
) -> list[QueryTelemetryRecord]:
    """List per-query telemetry records, optionally filtered by doc_id."""
    stmt = select(QueryTelemetryRecord).order_by(QueryTelemetryRecord.created_at.desc()).limit(limit)
    if doc_id is not None:
        stmt = (
            select(QueryTelemetryRecord)
            .where(QueryTelemetryRecord.doc_id == doc_id)
            .order_by(QueryTelemetryRecord.created_at.desc())
            .limit(limit)
        )
    return list(db.scalars(stmt).all())
