"""Qdrant client setup and dual-vector (Dense + BM25) collection management."""

from functools import lru_cache
import os
from qdrant_client import QdrantClient, models

DEFAULT_COLLECTION_NAME = "contracts_hybrid"
DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "bm25"
DENSE_MODEL_NAME = "BAAI/bge-small-en-v1.5"
SPARSE_MODEL_NAME = "Qdrant/bm25"
DENSE_DIM = 384


@lru_cache(maxsize=4)
def _get_cached_remote_qdrant_client(
    resolved_url: str,
    resolved_api_key: str | None = None,
) -> QdrantClient:
    """Reuse a single QdrantClient (and HTTP connection pool) per remote URL + API key."""
    no_proxy = os.environ.get("NO_PROXY", "")
    needed = {"localhost", "127.0.0.1"}
    existing = {h.strip() for h in no_proxy.split(",") if h.strip()}
    if not needed.issubset(existing):
        os.environ["NO_PROXY"] = ",".join(sorted(existing | needed))
    return QdrantClient(url=resolved_url, api_key=resolved_api_key)


def get_qdrant_client(
    url: str | None = None,
    path: str | None = None,
    api_key: str | None = None,
) -> QdrantClient:
    """Create a QdrantClient for a local path, ':memory:', or cached remote URL."""
    resolved_path = path if path is not None else os.getenv("QDRANT_PATH")
    if resolved_path:
        return QdrantClient(path=resolved_path)

    resolved_url = url or os.getenv("QDRANT_URL") or "http://localhost:6333"
    resolved_api_key = (
        api_key if api_key is not None else (os.getenv("QDRANT_API_KEY") or None)
    )
    return _get_cached_remote_qdrant_client(resolved_url, resolved_api_key)


def ensure_hybrid_collection(
    client: QdrantClient,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    recreate: bool = False,
) -> None:
    """Create the dual-vector Qdrant collection (Dense + BM25) if missing."""
    exists = client.collection_exists(collection_name)
    if exists and recreate:
        client.delete_collection(collection_name)
        exists = False

    if not exists:
        client.create_collection(
            collection_name=collection_name,
            vectors_config={
                DENSE_VECTOR_NAME: models.VectorParams(
                    size=DENSE_DIM,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                SPARSE_VECTOR_NAME: models.SparseVectorParams(
                    modifier=models.Modifier.IDF,
                )
            },
        )
