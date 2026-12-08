"""Qdrant client setup and dual-vector (Dense + BM25) collection management."""

import os
from qdrant_client import QdrantClient, models

DEFAULT_COLLECTION_NAME = "contracts_hybrid"
DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "bm25"
DENSE_MODEL_NAME = "BAAI/bge-small-en-v1.5"
SPARSE_MODEL_NAME = "Qdrant/bm25"
DENSE_DIM = 384


def get_qdrant_client(
    url: str = "http://localhost:6333",
    path: str | None = None,
) -> QdrantClient:
    """Create a QdrantClient for a local path, ':memory:', or remote URL."""
    if path is not None:
        return QdrantClient(path=path)

    no_proxy = os.environ.get("NO_PROXY", "")
    needed = {"localhost", "127.0.0.1"}
    existing = {h.strip() for h in no_proxy.split(",") if h.strip()}
    if not needed.issubset(existing):
        os.environ["NO_PROXY"] = ",".join(sorted(existing | needed))
    return QdrantClient(url=url)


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
