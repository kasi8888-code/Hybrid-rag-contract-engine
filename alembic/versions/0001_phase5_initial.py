"""Initial Phase 5 tables: documents, risk_reports, query_telemetry.

Revision ID: 0001_phase5_initial
Revises: 
Create Date: 2026-12-12 19:50:00
"""
from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0001_phase5_initial"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "documents",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("doc_id", sa.String(length=128), nullable=False),
        sa.Column("filename", sa.String(length=512), nullable=False),
        sa.Column("content_type", sa.String(length=128), nullable=True),
        sa.Column("file_size_bytes", sa.Integer(), nullable=False),
        sa.Column("storage_path", sa.String(length=1024), nullable=True),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("page_count", sa.Integer(), nullable=True),
        sa.Column("chunk_count", sa.Integer(), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("indexed_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(op.f("ix_documents_doc_id"), "documents", ["doc_id"], unique=True)
    op.create_index(op.f("ix_documents_status"), "documents", ["status"], unique=False)

    op.create_table(
        "risk_reports",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("doc_id", sa.String(length=128), nullable=True),
        sa.Column("rule_id", sa.String(length=128), nullable=True),
        sa.Column("query", sa.Text(), nullable=False),
        sa.Column("verdict", sa.String(length=32), nullable=False),
        sa.Column("risk_level", sa.String(length=16), nullable=False),
        sa.Column("explanation", sa.Text(), nullable=False),
        sa.Column("cited_chunk_ids", sa.JSON(), nullable=False),
        sa.Column("cited_spans", sa.JSON(), nullable=False),
        sa.Column("abstained", sa.Boolean(), nullable=False),
        sa.Column("abstention_reason", sa.Text(), nullable=True),
        sa.Column("top_rerank_score", sa.Float(), nullable=True),
        sa.Column("routing_strategy", sa.String(length=64), nullable=True),
        sa.Column("citation_verified", sa.Boolean(), nullable=False),
        sa.Column("citation_verification", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(op.f("ix_risk_reports_doc_id"), "risk_reports", ["doc_id"], unique=False)
    op.create_index(op.f("ix_risk_reports_rule_id"), "risk_reports", ["rule_id"], unique=False)

    op.create_table(
        "query_telemetry",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("report_id", sa.String(length=36), nullable=True),
        sa.Column("endpoint", sa.String(length=64), nullable=False),
        sa.Column("doc_id", sa.String(length=128), nullable=True),
        sa.Column("rule_id", sa.String(length=128), nullable=True),
        sa.Column("query", sa.Text(), nullable=False),
        sa.Column("routing_strategy", sa.String(length=64), nullable=True),
        sa.Column("total_latency_ms", sa.Float(), nullable=False),
        sa.Column("retrieval_latency_ms", sa.Float(), nullable=True),
        sa.Column("rerank_latency_ms", sa.Float(), nullable=True),
        sa.Column("llm_latency_ms", sa.Float(), nullable=True),
        sa.Column("verification_latency_ms", sa.Float(), nullable=True),
        sa.Column("top_rerank_score", sa.Float(), nullable=True),
        sa.Column("rerank_scores", sa.JSON(), nullable=False),
        sa.Column("prompt_tokens", sa.Integer(), nullable=True),
        sa.Column("completion_tokens", sa.Integer(), nullable=True),
        sa.Column("total_tokens", sa.Integer(), nullable=True),
        sa.Column("model_name", sa.String(length=128), nullable=True),
        sa.Column("abstained", sa.Boolean(), nullable=False),
        sa.Column("citation_verified", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["report_id"], ["risk_reports.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(op.f("ix_query_telemetry_doc_id"), "query_telemetry", ["doc_id"], unique=False)
    op.create_index(op.f("ix_query_telemetry_report_id"), "query_telemetry", ["report_id"], unique=False)


def downgrade() -> None:
    op.drop_index(op.f("ix_query_telemetry_report_id"), table_name="query_telemetry")
    op.drop_index(op.f("ix_query_telemetry_doc_id"), table_name="query_telemetry")
    op.drop_table("query_telemetry")

    op.drop_index(op.f("ix_risk_reports_rule_id"), table_name="risk_reports")
    op.drop_index(op.f("ix_risk_reports_doc_id"), table_name="risk_reports")
    op.drop_table("risk_reports")

    op.drop_index(op.f("ix_documents_status"), table_name="documents")
    op.drop_index(op.f("ix_documents_doc_id"), table_name="documents")
    op.drop_table("documents")
