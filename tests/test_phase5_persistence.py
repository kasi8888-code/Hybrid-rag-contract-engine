"""Tests for Phase 5: PostgreSQL persistence, Alembic migrations, telemetry, and async PDF upload."""

from __future__ import annotations

from pathlib import Path

from alembic import command
from alembic.config import Config
import httpx
import pymupdf
import pytest
from sqlalchemy import create_engine, inspect
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from hybrid_rag.api.app import app
from hybrid_rag.db import Base, get_db, normalize_database_url
from hybrid_rag.reasoning import LLMRiskOutput, QuotedSpan, RiskAssessmentEngine
from hybrid_rag.retrieval.baseline import SearchResult


def _make_pdf_bytes(text: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def _make_test_db():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    return sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def test_normalize_database_url_for_psycopg() -> None:
    assert normalize_database_url("postgres://u:p@host:5432/db") == "postgresql+psycopg://u:p@host:5432/db"
    assert normalize_database_url("postgresql://u:p@host:5432/db") == "postgresql+psycopg://u:p@host:5432/db"
    assert normalize_database_url("postgresql+psycopg://u:p@host:5432/db") == "postgresql+psycopg://u:p@host:5432/db"


def test_alembic_migration_upgrade_and_downgrade(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_file = tmp_path / "alembic_test.db"
    sqlite_url = f"sqlite:///{db_file}"
    monkeypatch.setenv("DATABASE_URL", sqlite_url)

    alembic_cfg = Config(str(Path(__file__).resolve().parents[1] / "alembic.ini"))
    alembic_cfg.set_main_option("sqlalchemy.url", sqlite_url)

    command.upgrade(alembic_cfg, "head")
    engine = create_engine(sqlite_url)
    tables = set(inspect(engine).get_table_names())
    assert {"documents", "risk_reports", "query_telemetry"}.issubset(tables)

    command.downgrade(alembic_cfg, "base")
    tables_after = set(inspect(engine).get_table_names())
    assert "documents" not in tables_after
    assert "risk_reports" not in tables_after
    assert "query_telemetry" not in tables_after
    engine.dispose()


@pytest.mark.anyio
async def test_async_pdf_upload_background_task_and_status(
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
        pdf_bytes = _make_pdf_bytes("1. Limitation of Liability\nLiability shall be capped at fees paid.")
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/documents/upload",
                params={"doc_id": "nda_001"},
                files={"file": ("nda.pdf", pdf_bytes, "application/pdf")},
            )
            assert resp.status_code == 202
            body = resp.json()
            assert body["doc_id"] == "nda_001"
            assert body["filename"] == "nda.pdf"
            assert body["status"] == "pending"

            status_resp = await client.get("/documents/nda_001")
            assert status_resp.status_code == 200
            status_body = status_resp.json()
            assert status_body["status"] == "indexed"
            assert status_body["page_count"] == 1
            assert status_body["chunk_count"] >= 1

            list_resp = await client.get("/documents")
            assert list_resp.status_code == 200
            assert len(list_resp.json()) == 1
    finally:
        app.dependency_overrides.clear()


@pytest.mark.anyio
async def test_assess_persists_risk_report_and_telemetry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session_factory = _make_test_db()

    def override_get_db():
        with session_factory() as db:
            yield db

    class FakeLLM:
        model = "fake-model-v1"
        last_usage = {"prompt_tokens": 120, "completion_tokens": 35, "total_tokens": 155}

        def analyze(self, query, chunks, rule=None):
            return LLMRiskOutput(
                verdict="Contradiction",
                risk_level="High",
                explanation="Liability is unlimited.",
                cited_chunk_ids=["c1", "fake_c9"],
                cited_spans=[QuotedSpan(chunk_id="c1", quote="Liability shall be unlimited.")],
            )

    class FakeQdrant:
        def collection_exists(self, name: str) -> bool:
            return True

    chunks = [
        SearchResult(
            chunk_id="c1",
            doc_id="doc-42",
            section_title="Liability",
            page_num=2,
            text="Liability shall be unlimited.",
            score=0.93,
        )
    ]

    app.dependency_overrides[get_db] = override_get_db
    monkeypatch.setattr("hybrid_rag.api.app.get_qdrant_client", lambda: FakeQdrant())
    monkeypatch.setattr("hybrid_rag.reasoning.engine.hybrid_search", lambda **kwargs: chunks)
    monkeypatch.setattr(
        "hybrid_rag.api.app._build_engine",
        lambda model, tau: RiskAssessmentEngine(llm_client=FakeLLM(), abstention_threshold=tau),
    )

    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/assess",
                json={"query": "Is liability capped?", "doc_id": "doc-42"},
            )
            assert resp.status_code == 200
            assess_body = resp.json()
            assert assess_body["citation_verified"] is False
            assert assess_body["cited_chunk_ids"] == ["c1"]
            assert assess_body["telemetry"]["total_tokens"] == 155
            assert assess_body["telemetry"]["model_name"] == "fake-model-v1"

            reports_resp = await client.get("/reports", params={"doc_id": "doc-42"})
            assert reports_resp.status_code == 200
            reports = reports_resp.json()
            assert len(reports) == 1
            assert reports[0]["verdict"] == "Contradiction"
            assert reports[0]["citation_verified"] is False

            tel_resp = await client.get("/telemetry", params={"doc_id": "doc-42"})
            assert tel_resp.status_code == 200
            telemetry = tel_resp.json()
            assert len(telemetry) == 1
            assert telemetry[0]["endpoint"] == "/assess"
            assert telemetry[0]["total_tokens"] == 155
            assert telemetry[0]["rerank_scores"] == [0.93]
            assert telemetry[0]["total_latency_ms"] >= 0.0
    finally:
        app.dependency_overrides.clear()
