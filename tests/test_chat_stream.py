"""Tests for streaming chat (/chat/stream) and text/markdown document upload."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from hybrid_rag.api.app import app
from hybrid_rag.db import Base, create_document_record, get_db, mark_stale_documents_failed
from hybrid_rag.retrieval.baseline import SearchResult
from hybrid_rag.retrieval.hybrid import HybridSearchTrace


def _make_test_db():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    return sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def _parse_sse(raw: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in raw.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = "message"
        data_line = "{}"
        for line in block.splitlines():
            if line.startswith("event: "):
                event_name = line[len("event: ") :].strip()
            elif line.startswith("data: "):
                data_line = line[len("data: ") :].strip()
        events.append((event_name, json.loads(data_line)))
    return events


@pytest.mark.anyio
async def test_chat_stream_hybrid_mode_returns_chunks_and_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session_factory = _make_test_db()

    def override_get_db():
        with session_factory() as db:
            yield db

    class FakeQdrant:
        def collection_exists(self, name: str) -> bool:
            return True

    chunk1 = SearchResult(
        chunk_id="doc_1::p2::c0001",
        doc_id="doc_1",
        section_title="Limitation of Liability",
        page_num=2,
        text="Total aggregate liability shall not exceed twelve months of fees.",
        score=0.91,
    )
    trace = HybridSearchTrace(
        query="liability cap",
        dense_top25=[
            SearchResult(**{**chunk1.model_dump(), "score": 0.84}),
        ],
        bm25_top25=[
            SearchResult(**{**chunk1.model_dump(), "score": 11.4}),
        ],
        rrf_top20=[
            SearchResult(**{**chunk1.model_dump(), "score": 0.0328}),
        ],
        reranked_top5=[chunk1],
        retrieval_latency_ms=14.2,
        rerank_latency_ms=22.5,
    )

    class FakeLLM:
        model = "fake-stream-model"

        def stream_chat(self, *, query, chunks, history=None):
            yield "Liability is capped at "
            yield "12 months of fees [1]."

    app.dependency_overrides[get_db] = override_get_db
    monkeypatch.setattr("hybrid_rag.api.app.get_qdrant_client", lambda: FakeQdrant())
    monkeypatch.setattr("hybrid_rag.api.app.hybrid_search_with_trace", lambda **kwargs: trace)
    monkeypatch.setattr("hybrid_rag.api.app._get_cached_llm_client", lambda model: FakeLLM())

    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/chat/stream",
                json={"query": "What is the liability cap?", "search_mode": "hybrid"},
            )
            assert resp.status_code == 200
            events = _parse_sse(resp.text)
            names = [e[0] for e in events]
            assert names[0] == "retrieval"
            assert "token" in names
            assert names[-1] == "done"

            retrieval_data = events[0][1]
            assert retrieval_data["search_mode"] == "hybrid"
            assert len(retrieval_data["chunks"]) == 1
            c = retrieval_data["chunks"][0]
            assert c["citation_index"] == 1
            assert c["rerank_score"] == pytest.approx(0.91)
            assert c["dense_score"] == pytest.approx(0.84)
            assert c["bm25_score"] == pytest.approx(11.4)

            done_data = events[-1][1]
            assert done_data["cited_indices"] == [1]
    finally:
        app.dependency_overrides.clear()


@pytest.mark.anyio
async def test_upload_markdown_document_is_supported(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session_factory = _make_test_db()

    def override_get_db():
        with session_factory() as db:
            yield db

    app.dependency_overrides[get_db] = override_get_db
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setattr("hybrid_rag.api.ingestion_worker.get_qdrant_client", lambda: object())
    monkeypatch.setattr(
        "hybrid_rag.api.ingestion_worker.index_chunks",
        lambda client, chunks, collection_name=None: len(list(chunks)),
    )

    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/documents/upload",
                params={"doc_id": "msa_md_1"},
                files={
                    "file": (
                        "msa_notes.md",
                        b"# 1. Term and Renewal\nThis agreement auto-renews annually unless 60 days notice is given.",
                        "text/markdown",
                    )
                },
            )
            assert resp.status_code == 202
            status_resp = await client.get("/documents/msa_md_1")
            assert status_resp.status_code == 200
            assert status_resp.json()["status"] == "indexed"
            assert status_resp.json()["chunk_count"] >= 1
    finally:
        app.dependency_overrides.clear()


@pytest.mark.anyio
async def test_delete_document_removes_db_qdrant_and_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session_factory = _make_test_db()

    def override_get_db():
        with session_factory() as db:
            yield db

    deleted_calls: list[str] = []

    class FakeQdrant:
        def collection_exists(self, name: str) -> bool:
            return True

        def delete(self, *, collection_name: str, points_selector, wait: bool = True):
            deleted_calls.append(collection_name)

    app.dependency_overrides[get_db] = override_get_db
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setattr("hybrid_rag.api.app.get_qdrant_client", lambda: FakeQdrant())
    monkeypatch.setattr("hybrid_rag.api.ingestion_worker.get_qdrant_client", lambda: FakeQdrant())
    monkeypatch.setattr(
        "hybrid_rag.api.ingestion_worker.index_chunks",
        lambda client, chunks, collection_name=None: len(list(chunks)),
    )

    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/documents/upload",
                params={"doc_id": "del_doc_1"},
                files={"file": ("temp.txt", b"Sample clause text for deletion test.", "text/plain")},
            )
            assert resp.status_code == 202
            uploaded_file = tmp_path / "uploads" / "del_doc_1.txt"
            assert uploaded_file.is_file()

            del_resp = await client.delete("/documents/del_doc_1")
            assert del_resp.status_code == 200
            body = del_resp.json()
            assert body == {
                "doc_id": "del_doc_1",
                "deleted": True,
                "qdrant_deleted": True,
                "file_deleted": True,
            }
            assert not uploaded_file.exists()
            assert len(deleted_calls) == 1

            missing = await client.get("/documents/del_doc_1")
            assert missing.status_code == 404
    finally:
        app.dependency_overrides.clear()


def test_mark_stale_documents_failed_recovers_interrupted_rows() -> None:
    session_factory = _make_test_db()
    with session_factory() as db:
        create_document_record(
            db,
            doc_id="stale_1",
            filename="book.pdf",
            file_size_bytes=13_800_000,
            storage_path="/tmp/book.pdf",
        )
        updated = mark_stale_documents_failed(db)
        assert updated == 1

        from hybrid_rag.db import get_document_by_doc_id

        rec = get_document_by_doc_id(db, "stale_1")
        assert rec is not None
        assert rec.status == "failed"
        assert "server restart" in (rec.error_message or "")


def test_get_qdrant_client_forwards_qdrant_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    from hybrid_rag.retrieval import qdrant_store

    captured: list[tuple[str, str | None]] = []

    class DummyQdrant:
        def __init__(self, *, url: str, api_key: str | None = None) -> None:
            captured.append((url, api_key))

    qdrant_store._get_cached_remote_qdrant_client.cache_clear()
    monkeypatch.delenv("QDRANT_PATH", raising=False)
    monkeypatch.setenv("QDRANT_URL", "https://example.qdrant.io:6333")
    monkeypatch.setenv("QDRANT_API_KEY", "secret-key-123")
    monkeypatch.setattr(qdrant_store, "QdrantClient", DummyQdrant)

    try:
        qdrant_store.get_qdrant_client()
        assert captured == [("https://example.qdrant.io:6333", "secret-key-123")]
    finally:
        qdrant_store._get_cached_remote_qdrant_client.cache_clear()
