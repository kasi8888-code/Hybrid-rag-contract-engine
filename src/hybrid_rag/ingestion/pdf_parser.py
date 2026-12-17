"""PDF-to-Markdown parser using PyMuPDF with strict page-number preservation."""

from pathlib import Path
import pymupdf

from hybrid_rag.ingestion.schemas import ParsedPage


def parse_pdf(pdf_path: str | Path, doc_id: str | None = None) -> list[ParsedPage]:
    """Parse a PDF file into a list of ParsedPage objects (1-based page numbers).

    Uses PyMuPDF's ``doc.to_markdown(pages=[i])`` to preserve headings and tables
    per page without losing provenance.
    """
    path = Path(pdf_path)
    resolved_doc_id = doc_id or path.stem
    pages: list[ParsedPage] = []

    with pymupdf.open(path) as doc:
        # Use structured markdown extraction for contracts/short PDFs (<=40 pages),
        # and fast plain-text extraction for large multi-hundred-page books.
        use_markdown = len(doc) <= 40
        for page_idx in range(len(doc)):
            md = doc.to_markdown(pages=[page_idx]) if use_markdown else ""
            if not md or not md.strip():
                md = doc[page_idx].get_text("text") or ""
            cleaned = md.strip()
            if cleaned:
                pages.append(
                    ParsedPage(
                        doc_id=resolved_doc_id,
                        page_num=page_idx + 1,
                        markdown=cleaned,
                    )
                )

    return pages


def parse_plain_text(doc_id: str, text: str) -> list[ParsedPage]:
    """Wrap a plain-text contract (e.g., from CUAD HF dataset) into a ParsedPage."""
    cleaned = text.strip()
    if not cleaned:
        return []
    return [ParsedPage(doc_id=doc_id, page_num=1, markdown=cleaned)]
