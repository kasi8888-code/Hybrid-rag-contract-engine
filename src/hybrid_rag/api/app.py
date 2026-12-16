"""FastAPI server exposing Hybrid RAG search, reasoning, async PDF upload, and audit endpoints."""

from contextlib import asynccontextmanager
from datetime import datetime
from functools import lru_cache
import os
from pathlib import Path
from typing import Any, Literal
import uuid

from fastapi import BackgroundTasks, Depends, FastAPI, File, HTTPException, Query, UploadFile
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from hybrid_rag.api.ingestion_worker import process_uploaded_pdf
from hybrid_rag.db import (
    create_document_record,
    get_db,
    get_document_by_doc_id,
    list_documents,
    list_risk_reports,
    list_telemetry,
    save_risk_report_and_telemetry,
)
from hybrid_rag.playbook import QueryRouter, load_playbook
from hybrid_rag.reasoning import (
    DEFAULT_ABSTENTION_THRESHOLD,
    OpenAICompatibleLLMClient,
    RiskAssessment,
    RiskAssessmentEngine,
)
from hybrid_rag.retrieval.baseline import (
    SearchResult,
    _get_dense_model,
    _get_sparse_model,
    bm25_search,
    dense_search,
)
from hybrid_rag.retrieval.hybrid import _get_reranker_model
from hybrid_rag.retrieval.qdrant_store import DEFAULT_COLLECTION_NAME, get_qdrant_client

DEFAULT_UPLOAD_DIR = Path("data/raw/uploads")


def _should_warmup_on_startup() -> bool:
    default_flag = "0" if os.getenv("PYTEST_CURRENT_TEST") else "1"
    return os.getenv("WARMUP_ON_STARTUP", default_flag).strip().lower() in {"1", "true", "yes"}


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    """Preload FastEmbed ONNX models on startup so the first request has zero cold-start stall."""
    if _should_warmup_on_startup():
        _get_dense_model()
        _get_sparse_model()
        _get_reranker_model()
    yield


app = FastAPI(
    title="Faithfulness-First Hybrid RAG API",
    version="0.6.0",
    description="Adaptive Hybrid RAG with Citation Verification, PostgreSQL Persistence, and Async PDF Ingestion.",
    lifespan=_lifespan,
)


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    mode: Literal["dense", "bm25", "both"] = "both"
    top_k: int = Field(default=5, ge=1, le=50)
    doc_id: str | None = None


class SearchResponse(BaseModel):
    query: str
    mode: str
    dense_results: list[SearchResult] | None = None
    bm25_results: list[SearchResult] | None = None


class AssessRequest(BaseModel):
    query: str = Field(..., min_length=1)
    doc_id: str | None = None
    rule_id: str | None = None
    abstention_threshold: float = DEFAULT_ABSTENTION_THRESHOLD
    use_section_filter: bool = False
    model: str | None = None


class PlaybookRunRequest(BaseModel):
    doc_id: str | None = None
    abstention_threshold: float = DEFAULT_ABSTENTION_THRESHOLD
    use_section_filter: bool = False
    model: str | None = None


class DocumentStatusResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    doc_id: str
    filename: str
    content_type: str | None = None
    file_size_bytes: int
    status: str
    page_count: int | None = None
    chunk_count: int | None = None
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime
    indexed_at: datetime | None = None


class RiskReportResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    doc_id: str | None = None
    rule_id: str | None = None
    query: str
    verdict: str
    risk_level: str
    explanation: str
    cited_chunk_ids: list[str]
    cited_spans: list[dict[str, Any]]
    abstained: bool
    abstention_reason: str | None = None
    top_rerank_score: float | None = None
    routing_strategy: str | None = None
    citation_verified: bool
    citation_verification: dict[str, Any] | None = None
    created_at: datetime


class QueryTelemetryResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    report_id: str | None = None
    endpoint: str
    doc_id: str | None = None
    rule_id: str | None = None
    query: str
    routing_strategy: str | None = None
    total_latency_ms: float
    retrieval_latency_ms: float | None = None
    rerank_latency_ms: float | None = None
    llm_latency_ms: float | None = None
    verification_latency_ms: float | None = None
    top_rerank_score: float | None = None
    rerank_scores: list[float]
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    model_name: str | None = None
    abstained: bool
    citation_verified: bool
    created_at: datetime


def _get_upload_dir() -> Path:
    return Path(os.getenv("UPLOAD_DIR", str(DEFAULT_UPLOAD_DIR)))


def _persist_assessment_safely(
    db: Session,
    *,
    endpoint: str,
    query: str,
    doc_id: str | None,
    assessment: RiskAssessment,
) -> None:
    try:
        save_risk_report_and_telemetry(
            db,
            endpoint=endpoint,
            query=query,
            doc_id=doc_id,
            assessment=assessment,
        )
    except SQLAlchemyError:
        db.rollback()


@app.get("/health")
def health() -> dict:
    """Check Qdrant connectivity and indexed point count."""
    client = get_qdrant_client()
    if not client.collection_exists(DEFAULT_COLLECTION_NAME):
        return {"status": "ok", "collection": DEFAULT_COLLECTION_NAME, "points_count": 0}
    info = client.get_collection(DEFAULT_COLLECTION_NAME)
    return {
        "status": "ok",
        "collection": DEFAULT_COLLECTION_NAME,
        "points_count": info.points_count,
    }


@app.post("/search", response_model=SearchResponse)
def search(req: SearchRequest) -> SearchResponse:
    """Run Dense-only, BM25-only, or both baseline retrievers."""
    client = get_qdrant_client()
    if not client.collection_exists(DEFAULT_COLLECTION_NAME):
        raise HTTPException(
            status_code=503,
            detail=f"Qdrant collection '{DEFAULT_COLLECTION_NAME}' does not exist yet. Run index_corpus first.",
        )

    dense_res = (
        dense_search(client, req.query, top_k=req.top_k, doc_id=req.doc_id)
        if req.mode in ("dense", "both")
        else None
    )
    bm25_res = (
        bm25_search(client, req.query, top_k=req.top_k, doc_id=req.doc_id)
        if req.mode in ("bm25", "both")
        else None
    )
    return SearchResponse(
        query=req.query,
        mode=req.mode,
        dense_results=dense_res,
        bm25_results=bm25_res,
    )


@lru_cache(maxsize=4)
def _get_cached_llm_client(model: str | None) -> OpenAICompatibleLLMClient | None:
    try:
        return OpenAICompatibleLLMClient(model=model)
    except ValueError:
        return None


def _build_engine(model: str | None, abstention_threshold: float) -> RiskAssessmentEngine:
    return RiskAssessmentEngine(
        llm_client=_get_cached_llm_client(model),
        router=QueryRouter(playbook=load_playbook()),
        abstention_threshold=abstention_threshold,
    )


@app.post("/assess", response_model=RiskAssessment)
def assess(req: AssessRequest, db: Session = Depends(get_db)) -> RiskAssessment:
    """Run routed hybrid retrieval, abstention gate, strict JSON reasoning, and persist audit log."""
    client = get_qdrant_client()
    if not client.collection_exists(DEFAULT_COLLECTION_NAME):
        raise HTTPException(
            status_code=503,
            detail=f"Qdrant collection '{DEFAULT_COLLECTION_NAME}' does not exist yet.",
        )
    engine = _build_engine(req.model, req.abstention_threshold)
    try:
        assessment = engine.assess_query(
            client=client,
            query=req.query,
            doc_id=req.doc_id,
            rule_id=req.rule_id,
            use_section_filter=req.use_section_filter,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    _persist_assessment_safely(
        db,
        endpoint="/assess",
        query=req.query,
        doc_id=req.doc_id,
        assessment=assessment,
    )
    return assessment


@app.post("/playbook/run", response_model=list[RiskAssessment])
def run_playbook_endpoint(
    req: PlaybookRunRequest,
    db: Session = Depends(get_db),
) -> list[RiskAssessment]:
    """Execute all Risk Playbook rules against a contract or corpus and persist reports."""
    client = get_qdrant_client()
    if not client.collection_exists(DEFAULT_COLLECTION_NAME):
        raise HTTPException(
            status_code=503,
            detail=f"Qdrant collection '{DEFAULT_COLLECTION_NAME}' does not exist yet.",
        )
    engine = _build_engine(req.model, req.abstention_threshold)
    try:
        assessments = engine.run_playbook(
            client=client,
            doc_id=req.doc_id,
            use_section_filter=req.use_section_filter,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    for assessment in assessments:
        _persist_assessment_safely(
            db,
            endpoint="/playbook/run",
            query=assessment.rule_id or "playbook_rule",
            doc_id=req.doc_id,
            assessment=assessment,
        )
    return assessments


@app.post("/documents/upload", response_model=DocumentStatusResponse, status_code=202)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    doc_id: str | None = Query(default=None),
    db: Session = Depends(get_db),
) -> DocumentStatusResponse:
    """Accept a PDF upload, persist metadata, and queue background parse -> chunk -> index."""
    filename = file.filename or "uploaded.pdf"
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded PDF file is empty.")

    resolved_doc_id = doc_id or f"doc_{uuid.uuid4().hex[:12]}"
    if get_document_by_doc_id(db, resolved_doc_id) is not None:
        raise HTTPException(status_code=409, detail=f"Document '{resolved_doc_id}' already exists.")

    upload_dir = _get_upload_dir()
    upload_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = upload_dir / f"{resolved_doc_id}.pdf"
    pdf_path.write_bytes(contents)

    record = create_document_record(
        db,
        doc_id=resolved_doc_id,
        filename=filename,
        file_size_bytes=len(contents),
        storage_path=str(pdf_path),
        content_type=file.content_type,
    )

    session_factory = sessionmaker(
        bind=db.get_bind(),
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
    )
    background_tasks.add_task(
        process_uploaded_pdf,
        doc_id=resolved_doc_id,
        pdf_path=pdf_path,
        session_factory=session_factory,
    )
    return DocumentStatusResponse.model_validate(record)


@app.get("/documents", response_model=list[DocumentStatusResponse])
def get_documents(
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db),
) -> list[DocumentStatusResponse]:
    """List uploaded contract documents and their ingestion statuses."""
    return [DocumentStatusResponse.model_validate(r) for r in list_documents(db, limit=limit)]


@app.get("/documents/{doc_id}", response_model=DocumentStatusResponse)
def get_document_status(
    doc_id: str,
    db: Session = Depends(get_db),
) -> DocumentStatusResponse:
    """Get metadata and background ingestion status for a specific document."""
    record = get_document_by_doc_id(db, doc_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
    return DocumentStatusResponse.model_validate(record)


@app.get("/reports", response_model=list[RiskReportResponse])
def get_reports(
    doc_id: str | None = None,
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db),
) -> list[RiskReportResponse]:
    """List persisted risk assessment reports."""
    records = list_risk_reports(db, doc_id=doc_id, limit=limit)
    return [RiskReportResponse.model_validate(r) for r in records]


@app.get("/telemetry", response_model=list[QueryTelemetryResponse])
def get_telemetry(
    doc_id: str | None = None,
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db),
) -> list[QueryTelemetryResponse]:
    """List per-query latency, reranker score, and token usage telemetry."""
    records = list_telemetry(db, doc_id=doc_id, limit=limit)
    return [QueryTelemetryResponse.model_validate(r) for r in records]
