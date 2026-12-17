"""Index ClauseChunk records into Qdrant with Dense + BM25 named vectors."""

from functools import lru_cache
import uuid
from pathlib import Path
from typing import Iterable

from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client import QdrantClient, models

from hybrid_rag.ingestion.schemas import ClauseChunk
from hybrid_rag.retrieval.qdrant_store import (
    DEFAULT_COLLECTION_NAME,
    DENSE_MODEL_NAME,
    DENSE_VECTOR_NAME,
    SPARSE_MODEL_NAME,
    SPARSE_VECTOR_NAME,
    ensure_hybrid_collection,
)


def load_chunks_jsonl(path: Path) -> list[ClauseChunk]:
    """Load and validate ClauseChunk records from a JSONL file."""
    chunks: list[ClauseChunk] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(ClauseChunk.model_validate_json(line))
    return chunks


def _chunk_point_id(chunk_id: str) -> str:
    """Return a deterministic UUID string for a chunk_id."""
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk_id))


@lru_cache(maxsize=1)
def _get_cached_dense_model() -> TextEmbedding:
    return TextEmbedding(model_name=DENSE_MODEL_NAME)


@lru_cache(maxsize=1)
def _get_cached_sparse_model() -> SparseTextEmbedding:
    return SparseTextEmbedding(model_name=SPARSE_MODEL_NAME)


def index_chunks(
    client: QdrantClient,
    chunks: Iterable[ClauseChunk],
    collection_name: str = DEFAULT_COLLECTION_NAME,
    batch_size: int = 64,
    recreate: bool = False,
) -> int:
    """Embed and upsert ClauseChunk objects into Qdrant (Dense + BM25)."""
    chunk_list = list(chunks)
    if not chunk_list:
        return 0

    ensure_hybrid_collection(client, collection_name=collection_name, recreate=recreate)

    dense_model = _get_cached_dense_model()
    sparse_model = _get_cached_sparse_model()

    total_indexed = 0
    for start in range(0, len(chunk_list), batch_size):
        batch = chunk_list[start : start + batch_size]
        texts = [f"{c.section_title}\n{c.text}" for c in batch]

        dense_vecs = list(dense_model.embed(texts))
        sparse_vecs = list(sparse_model.embed(texts))

        points: list[models.PointStruct] = []
        for chunk, d_vec, s_vec in zip(batch, dense_vecs, sparse_vecs):
            points.append(
                models.PointStruct(
                    id=_chunk_point_id(chunk.chunk_id),
                    vector={
                        DENSE_VECTOR_NAME: d_vec.tolist(),
                        SPARSE_VECTOR_NAME: models.SparseVector(
                            indices=s_vec.indices.tolist(),
                            values=s_vec.values.tolist(),
                        ),
                    },
                    payload=chunk.model_dump(),
                )
            )

        client.upsert(collection_name=collection_name, points=points, wait=True)
        total_indexed += len(points)
        print(f"Indexed {total_indexed}/{len(chunk_list)} chunks...")

    return total_indexed
