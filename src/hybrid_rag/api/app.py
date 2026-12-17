"""FastAPI server exposing Hybrid RAG search, reasoning, async PDF upload, and audit endpoints."""

from contextlib import asynccontextmanager
from datetime import datetime
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Literal
import uuid

from fastapi import BackgroundTasks, Depends, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from qdrant_client import models as qdrant_models
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from hybrid_rag.api.ingestion_worker import process_uploaded_pdf
from hybrid_rag.db import (
    create_document_record,
    delete_document_record,
    get_db,
    get_document_by_doc_id,
    get_session_factory,
    list_documents,
    list_risk_reports,
    list_telemetry,
    mark_stale_documents_failed,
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
from hybrid_rag.retrieval.hybrid import _get_reranker_model, hybrid_search_with_trace
from hybrid_rag.retrieval.qdrant_store import DEFAULT_COLLECTION_NAME, get_qdrant_client

DEFAULT_UPLOAD_DIR = Path("data/raw/uploads")


def _should_warmup_on_startup() -> bool:
    default_flag = "0" if os.getenv("PYTEST_CURRENT_TEST") else "1"
    return os.getenv("WARMUP_ON_STARTUP", default_flag).strip().lower() in {"1", "true", "yes"}


_models_ready = False


def _warmup_models_background() -> None:
    """Load FastEmbed ONNX models in the background without blocking HTTP startup."""
    global _models_ready
    try:
        _get_dense_model()
        _get_sparse_model()
        _get_reranker_model()
        _models_ready = True
    except Exception:
        _models_ready = False


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    """Recover stale ingestion jobs and kick off non-blocking ONNX model warmup on startup."""
    if not os.getenv("PYTEST_CURRENT_TEST"):
        try:
            with get_session_factory()() as db:
                mark_stale_documents_failed(db)
        except SQLAlchemyError:
            pass
    if _should_warmup_on_startup():
        threading.Thread(
            target=_warmup_models_background,
            name="fastembed-warmup",
            daemon=True,
        ).start()
    yield


app = FastAPI(
    title="Faithfulness-First Hybrid RAG API",
    version="0.6.0",
    description="Adaptive Hybrid RAG with Citation Verification, PostgreSQL Persistence, and Async PDF Ingestion.",
    lifespan=_lifespan,
)

_cors_origins_env = os.getenv(
    "CORS_ORIGINS",
    "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://127.0.0.1:3000",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in _cors_origins_env.split(",") if origin.strip()],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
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


class ChatHistoryItem(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1)


class ChatStreamRequest(BaseModel):
    query: str = Field(..., min_length=1)
    doc_id: str | None = None
    search_mode: Literal["hybrid", "dense", "bm25"] = "hybrid"
    top_k: int = Field(default=5, ge=1, le=20)
    history: list[ChatHistoryItem] = Field(default_factory=list)
    model: str | None = None


class RetrievedChunkPayload(BaseModel):
    citation_index: int
    chunk_id: str
    doc_id: str
    filename: str | None = None
    section_title: str
    page_num: int
    text: str
    score: float
    score_type: Literal["rerank", "dense", "bm25"]
    dense_score: float | None = None
    bm25_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None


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


class DeleteDocumentResponse(BaseModel):
    doc_id: str
    deleted: bool
    qdrant_deleted: bool
    file_deleted: bool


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
    """Check Qdrant connectivity, indexed point count, and model warmup state."""
    client = get_qdrant_client()
    if not client.collection_exists(DEFAULT_COLLECTION_NAME):
        return {
            "status": "ok",
            "collection": DEFAULT_COLLECTION_NAME,
            "points_count": 0,
            "models_ready": _models_ready,
        }
    info = client.get_collection(DEFAULT_COLLECTION_NAME)
    return {
        "status": "ok",
        "collection": DEFAULT_COLLECTION_NAME,
        "points_count": info.points_count,
        "models_ready": _models_ready,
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


ALLOWED_UPLOAD_EXTENSIONS = {".pdf", ".txt", ".md", ".markdown"}


def _sse_event(event_name: str, data: dict[str, Any]) -> str:
    return f"event: {event_name}\ndata: {json.dumps(data)}\n\n"


def _resolve_doc_filenames(db: Session, doc_ids: list[str]) -> dict[str, str]:
    if not doc_ids:
        return {}
    try:
        records = list_documents(db, limit=200)
        return {r.doc_id: r.filename for r in records if r.doc_id in set(doc_ids)}
    except SQLAlchemyError:
        db.rollback()
        return {}


@app.post("/chat/stream")
def chat_stream(req: ChatStreamRequest, db: Session = Depends(get_db)) -> StreamingResponse:
    """Retrieve chunks using Hybrid (Dense + BM25 + RRF + Rerank), Dense, or BM25 and stream the grounded answer via SSE."""
    t_total_start = time.perf_counter()
    client = get_qdrant_client()
    collection_exists = client.collection_exists(DEFAULT_COLLECTION_NAME)

    retrieved_payloads: list[RetrievedChunkPayload] = []
    final_chunks: list[SearchResult] = []
    routing_strategy: str | None = None
    retrieval_latency_ms = 0.0
    rerank_latency_ms: float | None = None

    if collection_exists:
        if req.search_mode == "hybrid":
            router = QueryRouter(playbook=load_playbook())
            plan = router.route_query(query=req.query, doc_id=req.doc_id)
            routing_strategy = plan.strategy
            trace = hybrid_search_with_trace(
                client=client,
                query=plan.query,
                retrieve_k=25,
                fusion_k=max(12, req.top_k),
                rerank_k=req.top_k,
                doc_id=plan.doc_id,
                section_titles=plan.section_titles,
                dense_weight=plan.dense_weight,
                bm25_weight=plan.bm25_weight,
                collection_name=DEFAULT_COLLECTION_NAME,
            )
            final_chunks = trace.reranked_top5
            retrieval_latency_ms = trace.retrieval_latency_ms
            rerank_latency_ms = trace.rerank_latency_ms
            dense_map = {item.chunk_id: float(item.score) for item in trace.dense_top25}
            bm25_map = {item.chunk_id: float(item.score) for item in trace.bm25_top25}
            rrf_map = {item.chunk_id: float(item.score) for item in trace.rrf_top20}
            filename_map = _resolve_doc_filenames(db, [c.doc_id for c in final_chunks])
            for idx, chunk in enumerate(final_chunks, start=1):
                retrieved_payloads.append(
                    RetrievedChunkPayload(
                        citation_index=idx,
                        chunk_id=chunk.chunk_id,
                        doc_id=chunk.doc_id,
                        filename=filename_map.get(chunk.doc_id),
                        section_title=chunk.section_title,
                        page_num=chunk.page_num,
                        text=chunk.text,
                        score=float(chunk.score),
                        score_type="rerank",
                        dense_score=dense_map.get(chunk.chunk_id),
                        bm25_score=bm25_map.get(chunk.chunk_id),
                        rrf_score=rrf_map.get(chunk.chunk_id),
                        rerank_score=float(chunk.score),
                    )
                )
        elif req.search_mode == "dense":
            t_ret = time.perf_counter()
            final_chunks = dense_search(
                client=client,
                query=req.query,
                top_k=req.top_k,
                doc_id=req.doc_id,
                collection_name=DEFAULT_COLLECTION_NAME,
            )
            retrieval_latency_ms = round((time.perf_counter() - t_ret) * 1000.0, 2)
            routing_strategy = "dense_only"
            filename_map = _resolve_doc_filenames(db, [c.doc_id for c in final_chunks])
            for idx, chunk in enumerate(final_chunks, start=1):
                retrieved_payloads.append(
                    RetrievedChunkPayload(
                        citation_index=idx,
                        chunk_id=chunk.chunk_id,
                        doc_id=chunk.doc_id,
                        filename=filename_map.get(chunk.doc_id),
                        section_title=chunk.section_title,
                        page_num=chunk.page_num,
                        text=chunk.text,
                        score=float(chunk.score),
                        score_type="dense",
                        dense_score=float(chunk.score),
                    )
                )
        else:
            t_ret = time.perf_counter()
            final_chunks = bm25_search(
                client=client,
                query=req.query,
                top_k=req.top_k,
                doc_id=req.doc_id,
                collection_name=DEFAULT_COLLECTION_NAME,
            )
            retrieval_latency_ms = round((time.perf_counter() - t_ret) * 1000.0, 2)
            routing_strategy = "bm25_only"
            filename_map = _resolve_doc_filenames(db, [c.doc_id for c in final_chunks])
            for idx, chunk in enumerate(final_chunks, start=1):
                retrieved_payloads.append(
                    RetrievedChunkPayload(
                        citation_index=idx,
                        chunk_id=chunk.chunk_id,
                        doc_id=chunk.doc_id,
                        filename=filename_map.get(chunk.doc_id),
                        section_title=chunk.section_title,
                        page_num=chunk.page_num,
                        text=chunk.text,
                        score=float(chunk.score),
                        score_type="bm25",
                        bm25_score=float(chunk.score),
                    )
                )

    llm_client = _get_cached_llm_client(req.model)
    history_dicts = [h.model_dump() for h in req.history]

    def event_generator():
        yield _sse_event(
            "retrieval",
            {
                "search_mode": req.search_mode,
                "routing_strategy": routing_strategy,
                "retrieval_latency_ms": retrieval_latency_ms,
                "rerank_latency_ms": rerank_latency_ms,
                "chunks": [p.model_dump() for p in retrieved_payloads],
            },
        )

        accumulated = []
        t_llm_start = time.perf_counter()
        llm_latency_ms: float | None = None

        if not collection_exists or not final_chunks:
            fallback = (
                "No indexed chunks matched this query"
                + (f" within document `{req.doc_id}`" if req.doc_id else "")
                + ". Upload and index a PDF or text document in the left sidebar, or switch search modes to broaden retrieval."
            )
            for token in fallback.split(" "):
                piece = token + " "
                accumulated.append(piece)
                yield _sse_event("token", {"delta": piece})
        elif llm_client is None:
            summary_lines = [
                "No LLM API key is configured on the server, so retrieval ran without generation. Top matched passages:\n\n"
            ]
            for item in retrieved_payloads:
                snippet = item.text.strip().replace("\n", " ")[:220]
                summary_lines.append(
                    f"- **{item.section_title}** (Page {item.page_num}) [{item.citation_index}]: {snippet}...\n"
                )
            text_out = "".join(summary_lines)
            for idx in range(0, len(text_out), 24):
                piece = text_out[idx : idx + 24]
                accumulated.append(piece)
                yield _sse_event("token", {"delta": piece})
        else:
            try:
                for delta in llm_client.stream_chat(
                    query=req.query,
                    chunks=final_chunks,
                    history=history_dicts,
                ):
                    accumulated.append(delta)
                    yield _sse_event("token", {"delta": delta})
                llm_latency_ms = round((time.perf_counter() - t_llm_start) * 1000.0, 2)
            except Exception as exc:
                err_msg = f"\n\nGeneration interrupted: {exc}"
                accumulated.append(err_msg)
                yield _sse_event("token", {"delta": err_msg})

        full_text = "".join(accumulated)
        cited_indices = sorted(
            {
                int(match)
                for match in re.findall(r"\[(\d+)\]", full_text)
                if 1 <= int(match) <= len(retrieved_payloads)
            }
        )
        total_latency_ms = round((time.perf_counter() - t_total_start) * 1000.0, 2)
        yield _sse_event(
            "done",
            {
                "search_mode": req.search_mode,
                "routing_strategy": routing_strategy,
                "retrieval_latency_ms": retrieval_latency_ms,
                "rerank_latency_ms": rerank_latency_ms,
                "llm_latency_ms": llm_latency_ms,
                "total_latency_ms": total_latency_ms,
                "model_name": getattr(llm_client, "model", None),
                "cited_indices": cited_indices,
            },
        )

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/documents/upload", response_model=DocumentStatusResponse, status_code=202)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    doc_id: str | None = Query(default=None),
    db: Session = Depends(get_db),
) -> DocumentStatusResponse:
    """Accept a PDF, TXT, or Markdown upload, persist metadata, and queue background parse -> chunk -> index."""
    filename = file.filename or "uploaded.pdf"
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_UPLOAD_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Upload a .pdf, .txt, or .md document.",
        )

    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded document is empty.")

    resolved_doc_id = doc_id or f"doc_{uuid.uuid4().hex[:12]}"
    if get_document_by_doc_id(db, resolved_doc_id) is not None:
        raise HTTPException(status_code=409, detail=f"Document '{resolved_doc_id}' already exists.")

    upload_dir = _get_upload_dir()
    upload_dir.mkdir(parents=True, exist_ok=True)
    doc_path = upload_dir / f"{resolved_doc_id}{suffix}"
    doc_path.write_bytes(contents)

    record = create_document_record(
        db,
        doc_id=resolved_doc_id,
        filename=filename,
        file_size_bytes=len(contents),
        storage_path=str(doc_path),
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
        pdf_path=doc_path,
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


@app.delete("/documents/{doc_id}", response_model=DeleteDocumentResponse)
def delete_document(
    doc_id: str,
    db: Session = Depends(get_db),
) -> DeleteDocumentResponse:
    """Delete a document record, its Qdrant vectors, and its uploaded file on disk."""
    storage_path = delete_document_record(db, doc_id)
    if storage_path is None:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")

    qdrant_deleted = False
    try:
        client = get_qdrant_client()
        if client.collection_exists(DEFAULT_COLLECTION_NAME):
            client.delete(
                collection_name=DEFAULT_COLLECTION_NAME,
                points_selector=qdrant_models.FilterSelector(
                    filter=qdrant_models.Filter(
                        must=[
                            qdrant_models.FieldCondition(
                                key="doc_id",
                                match=qdrant_models.MatchValue(value=doc_id),
                            )
                        ]
                    )
                ),
                wait=True,
            )
            qdrant_deleted = True
    except Exception:
        qdrant_deleted = False

    file_deleted = False
    if storage_path:
        try:
            path_obj = Path(storage_path)
            if path_obj.is_file():
                path_obj.unlink()
                file_deleted = True
        except OSError:
            file_deleted = False

    return DeleteDocumentResponse(
        doc_id=doc_id,
        deleted=True,
        qdrant_deleted=qdrant_deleted,
        file_deleted=file_deleted,
    )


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
