"""Phase 5 PostgreSQL persistence package."""

from hybrid_rag.db.models import Base, DocumentRecord, QueryTelemetryRecord, RiskReportRecord
from hybrid_rag.db.repository import (
    create_document_record,
    delete_document_record,
    get_document_by_doc_id,
    list_documents,
    list_risk_reports,
    list_telemetry,
    mark_stale_documents_failed,
    save_risk_report_and_telemetry,
    update_document_status,
)
from hybrid_rag.db.session import (
    DEFAULT_DATABASE_URL,
    create_db_engine,
    get_database_url,
    get_db,
    get_session_factory,
    init_db,
    normalize_database_url,
)

__all__ = [
    "Base",
    "DEFAULT_DATABASE_URL",
    "DocumentRecord",
    "QueryTelemetryRecord",
    "RiskReportRecord",
    "create_db_engine",
    "create_document_record",
    "delete_document_record",
    "get_database_url",
    "get_db",
    "get_document_by_doc_id",
    "get_session_factory",
    "init_db",
    "list_documents",
    "list_risk_reports",
    "list_telemetry",
    "mark_stale_documents_failed",
    "normalize_database_url",
    "save_risk_report_and_telemetry",
    "update_document_status",
]
