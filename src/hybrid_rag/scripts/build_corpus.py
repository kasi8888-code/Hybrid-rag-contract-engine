"""Build the clause-chunked JSONL corpus from CUAD contracts and/or PDFs."""

import argparse
from pathlib import Path
from datasets import load_from_disk

from hybrid_rag.ingestion.chunker import chunk_pages
from hybrid_rag.ingestion.pdf_parser import parse_pdf, parse_plain_text
from hybrid_rag.ingestion.schemas import ClauseChunk


def build_cuad_corpus(
    cuad_dir: Path = Path("data/raw/cuad"),
    pdf_dir: Path = Path("data/raw/pdfs"),
    output_path: Path = Path("data/processed/cuad_chunks.jsonl"),
    limit: int = 50,
    max_chars: int = 1800,
    overlap_chars: int = 200,
) -> list[ClauseChunk]:
    """Ingest CUAD contracts and local PDFs into a verified JSONL corpus."""
    all_chunks: list[ClauseChunk] = []
    doc_count = 0

    # 1. Ingest any local PDFs first (via PyMuPDF)
    if pdf_dir.exists():
        pdf_files = sorted(pdf_dir.glob("*.pdf"))
        for pdf_path in pdf_files:
            pages = parse_pdf(pdf_path)
            chunks = chunk_pages(pages, max_chars=max_chars, overlap_chars=overlap_chars)
            all_chunks.extend(chunks)
            doc_count += 1

    # 2. Ingest unique contracts from cached CUAD dataset
    if cuad_dir.exists():
        ds = load_from_disk(str(cuad_dir))
        seen_titles: set[str] = set()
        for split_name in ("train", "test"):
            if split_name not in ds:
                continue
            for row in ds[split_name]:
                title = row["title"]
                if title in seen_titles:
                    continue
                seen_titles.add(title)
                pages = parse_plain_text(doc_id=title, text=row["context"])
                chunks = chunk_pages(pages, max_chars=max_chars, overlap_chars=overlap_chars)
                all_chunks.extend(chunks)
                doc_count += 1
                if limit > 0 and len(seen_titles) >= limit:
                    break
            if limit > 0 and len(seen_titles) >= limit:
                break

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for chunk in all_chunks:
            f.write(chunk.model_dump_json() + "\n")

    avg_len = sum(len(c.text) for c in all_chunks) / max(len(all_chunks), 1)
    max_len = max((len(c.text) for c in all_chunks), default=0)
    print(f"Processed {doc_count} documents -> {len(all_chunks)} chunks")
    print(f"Avg chunk length: {avg_len:.1f} chars | Max chunk length: {max_len} chars")
    print(f"Saved JSONL corpus to {output_path}")
    return all_chunks


def main() -> None:
    parser = argparse.ArgumentParser(description="Build clause-chunked JSONL corpus.")
    parser.add_argument("--limit", type=int, default=50, help="Max CUAD contracts (0 = all)")
    parser.add_argument("--max-chars", type=int, default=1800, help="Max chars per chunk")
    parser.add_argument("--overlap-chars", type=int, default=200, help="Overlap fallback chars")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/cuad_chunks.jsonl"),
        help="Output JSONL path",
    )
    args = parser.parse_args()
    build_cuad_corpus(
        output_path=args.output,
        limit=args.limit,
        max_chars=args.max_chars,
        overlap_chars=args.overlap_chars,
    )


if __name__ == "__main__":
    main()
