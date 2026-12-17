"""Background task worker for asynchronous PDF parse -> chunk -> Qdrant index workflows."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from qdrant_client import QdrantClient
from sqlalchemy.orm import Session, sessionmaker

from hybrid_rag.db.repository import update_document_status
from hybrid_rag.db.session import get_session_factory
from hybrid_rag.ingestion.chunker import chunk_pages
from hybrid_rag.ingestion.pdf_parser import parse_pdf, parse_plain_text
from hybrid_rag.retrieval.indexer import index_chunks
from hybrid_rag.retrieval.qdrant_store import DEFAULT_COLLECTION_NAME, get_qdrant_client


def process_uploaded_pdf(
    *,
    doc_id: str,
    pdf_path: Path,
    session_factory: sessionmaker[Session] | None = None,
    qdrant_client_factory: Callable[[], QdrantClient] | None = None,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> None:
    """Parse an uploaded PDF or text/markdown document, chunk clauses, index into Qdrant, and update DB status."""
    factory = session_factory or get_session_factory()
    client_factory = qdrant_client_factory or get_qdrant_client
    with factory() as db:
        update_document_status(db, doc_id, status="processing")

    try:
        suffix = pdf_path.suffix.lower()
        if suffix == ".pdf":
            pages = parse_pdf(pdf_path, doc_id=doc_id)
        else:
            raw_text = pdf_path.read_text(encoding="utf-8", errors="replace")
            pages = parse_plain_text(doc_id=doc_id, text=raw_text)
        chunks = chunk_pages(pages)
        qdrant_client = client_factory()
        indexed_count = index_chunks(
            qdrant_client,
            chunks,
            collection_name=collection_name,
        )
        with factory() as db:
            update_document_status(
                db,
                doc_id,
                status="indexed",
                page_count=len(pages),
                chunk_count=indexed_count,
                error_message=None,
            )
    except Exception as exc:
        with factory() as db:
            update_document_status(
                db,
                doc_id,
                status="failed",
                error_message=str(exc),
            )
