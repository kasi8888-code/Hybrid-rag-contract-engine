"""Database engine and session management for PostgreSQL (SQLAlchemy 2.0 + psycopg)."""

from __future__ import annotations

import os
from collections.abc import Generator
from functools import lru_cache
from pathlib import Path

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from hybrid_rag.db.models import Base

DEFAULT_DATABASE_URL = "postgresql+psycopg://postgres:postgres@localhost:5432/hybrid_rag"


def _load_dotenv_if_present(dotenv_path: Path | None = None) -> None:
    """Populate os.environ from .env without overriding already-set variables."""
    path = dotenv_path or (Path.cwd() / ".env")
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


def normalize_database_url(url: str) -> str:
    """Normalize postgres:// or postgresql:// URLs to use the psycopg v3 driver."""
    if url.startswith("postgres://"):
        return "postgresql+psycopg://" + url[len("postgres://") :]
    if url.startswith("postgresql://"):
        return "postgresql+psycopg://" + url[len("postgresql://") :]
    return url


def get_database_url(database_url: str | None = None) -> str:
    """Resolve database URL from argument, DATABASE_URL env var, or default."""
    _load_dotenv_if_present()
    raw = database_url or os.getenv("DATABASE_URL") or DEFAULT_DATABASE_URL
    return normalize_database_url(raw)


@lru_cache(maxsize=4)
def create_db_engine(database_url: str | None = None) -> Engine:
    """Create and cache a SQLAlchemy 2.0 Engine."""
    resolved_url = get_database_url(database_url)
    connect_args = {"check_same_thread": False} if resolved_url.startswith("sqlite") else {}
    return create_engine(
        resolved_url,
        pool_pre_ping=True,
        connect_args=connect_args,
    )


def get_session_factory(database_url: str | None = None) -> sessionmaker[Session]:
    """Return a configured sessionmaker bound to the resolved Engine."""
    engine = create_db_engine(database_url)
    return sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def init_db(database_url: str | None = None) -> None:
    """Create all tables directly (useful for local/test SQLite or quick bootstrap)."""
    engine = create_db_engine(database_url)
    Base.metadata.create_all(bind=engine)


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a database Session per request."""
    session_local = get_session_factory()
    db = session_local()
    try:
        yield db
    finally:
        db.close()
