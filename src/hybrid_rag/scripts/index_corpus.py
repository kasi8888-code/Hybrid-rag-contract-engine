"""CLI script to index data/processed/cuad_chunks.jsonl into Qdrant."""

import argparse
from pathlib import Path

from hybrid_rag.retrieval.indexer import index_chunks, load_chunks_jsonl
from hybrid_rag.retrieval.qdrant_store import DEFAULT_COLLECTION_NAME, get_qdrant_client


def main() -> None:
    parser = argparse.ArgumentParser(description="Index clause chunks into Qdrant.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/processed/cuad_chunks.jsonl"),
        help="Path to JSONL corpus",
    )
    parser.add_argument("--collection", type=str, default=DEFAULT_COLLECTION_NAME)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--recreate", action="store_true", help="Drop and recreate collection")
    parser.add_argument("--limit", type=int, default=0, help="Optional max chunks to index (0 = all)")
    args = parser.parse_args()

    chunks = load_chunks_jsonl(args.input)
    if args.limit > 0:
        chunks = chunks[: args.limit]

    client = get_qdrant_client()
    count = index_chunks(
        client=client,
        chunks=chunks,
        collection_name=args.collection,
        batch_size=args.batch_size,
        recreate=args.recreate,
    )
    print(f"Finished indexing {count} chunks into '{args.collection}'.")


if __name__ == "__main__":
    main()
