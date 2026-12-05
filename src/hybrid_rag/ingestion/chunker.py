"""Clause-aware legal document chunker with overlap fallback (no LangChain)."""

import re
from typing import Iterable

from hybrid_rag.ingestion.schemas import ClauseChunk, ParsedPage

# Regex patterns for legal headings and numbered clauses
_MD_HEADING_RE = re.compile(r"^#{1,4}\s+(.+)$")
_ARTICLE_SECTION_RE = re.compile(
    r"^(?:ARTICLE|Article|SECTION|Section|EXHIBIT|Exhibit|SCHEDULE|Schedule|APPENDIX|ANNEX)\s+"
    r"(?:[IVXLCDM]+|\d+(?:\.\d+)*)(?:[.:)\-\s]+.*)?$"
)
_NUMBERED_CLAUSE_RE = re.compile(
    r"^(?P<num>\d+(?:\.\d+){0,3})[.)]?\s+(?P<title>[A-Z][A-Za-z0-9\s,&'\"()/-]{2,90})(?:\.|:|$)"
)
_ALL_CAPS_HEADING_RE = re.compile(r"^[A-Z][A-Z0-9\s,&'\"()/-]{3,80}$")


def detect_heading(line: str) -> str | None:
    """Return a clean section title if `line` looks like a legal heading/clause start."""
    stripped = line.strip()
    if not stripped or len(stripped) > 120:
        return None

    md_match = _MD_HEADING_RE.match(stripped)
    if md_match:
        return md_match.group(1).strip(" *#_:")

    if _ARTICLE_SECTION_RE.match(stripped):
        return stripped.rstrip(".: ")

    num_match = _NUMBERED_CLAUSE_RE.match(stripped)
    if num_match:
        # Avoid matching plain years or single-word fragments unless clearly titled
        title_part = num_match.group("title").strip()
        if len(title_part.split()) <= 10:
            return f"{num_match.group('num')} {title_part}".strip(".: ")

    if _ALL_CAPS_HEADING_RE.match(stripped) and any(c.isalpha() for c in stripped):
        # Ignore short Roman numerals or page markers alone
        if len(stripped) >= 5:
            return stripped

    return None


def _split_with_overlap(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    """Split oversized text into chunks <= max_chars with word-boundary overlap."""
    cleaned = text.strip()
    if len(cleaned) <= max_chars:
        return [cleaned] if cleaned else []

    chunks: list[str] = []
    start = 0
    text_len = len(cleaned)

    while start < text_len:
        end = min(start + max_chars, text_len)
        if end < text_len:
            # Prefer breaking on a paragraph or sentence/space boundary
            para_break = cleaned.rfind("\n\n", start + max_chars // 2, end)
            if para_break != -1:
                end = para_break
            else:
                space_break = cleaned.rfind(" ", start + max_chars // 2, end)
                if space_break != -1:
                    end = space_break

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= text_len:
            break

        next_start = max(end - overlap_chars, start + 1)
        # Align next_start to a word boundary if possible
        if next_start > 0 and next_start < text_len and cleaned[next_start - 1] != " ":
            next_space = cleaned.find(" ", next_start)
            if next_space != -1 and next_space < end:
                next_start = next_space + 1
        start = next_start

    return chunks


def chunk_pages(
    pages: Iterable[ParsedPage],
    max_chars: int = 1800,
    overlap_chars: int = 200,
    min_chunk_chars: int = 40,
) -> list[ClauseChunk]:
    """Split ParsedPage objects into ClauseChunk objects preserving clause boundaries.

    Args:
        pages: Ordered ParsedPage objects for a single document.
        max_chars: Maximum character length before overlap fallback triggers.
        overlap_chars: Character overlap used when splitting oversized clauses.
        min_chunk_chars: Minimum chunk size; tiny trailing fragments are merged or kept if standalone.
    """
    ordered_pages = sorted(pages, key=lambda p: p.page_num)
    if not ordered_pages:
        return []

    doc_id = ordered_pages[0].doc_id
    sections: list[tuple[str, int, str]] = []  # (section_title, start_page, text)

    current_title = "Preamble"
    current_page = ordered_pages[0].page_num
    buffer_lines: list[str] = []

    def _flush() -> None:
        text = "\n".join(buffer_lines).strip()
        if text:
            sections.append((current_title, current_page, text))
        buffer_lines.clear()

    for page in ordered_pages:
        for raw_line in page.markdown.splitlines():
            heading = detect_heading(raw_line)
            if heading is not None:
                # Flush previous section if it has meaningful body content
                existing = "\n".join(buffer_lines).strip()
                if len(existing) >= min_chunk_chars:
                    _flush()
                    current_page = page.page_num
                elif not existing:
                    current_page = page.page_num
                current_title = heading
                buffer_lines.append(raw_line.strip())
            else:
                if not buffer_lines:
                    current_page = page.page_num
                buffer_lines.append(raw_line)

    _flush()

    chunks: list[ClauseChunk] = []
    chunk_idx = 0
    for title, page_num, sec_text in sections:
        for piece in _split_with_overlap(sec_text, max_chars=max_chars, overlap_chars=overlap_chars):
            chunks.append(
                ClauseChunk(
                    chunk_id=f"{doc_id}::p{page_num}::c{chunk_idx:04d}",
                    doc_id=doc_id,
                    section_title=title,
                    page_num=page_num,
                    text=piece,
                )
            )
            chunk_idx += 1

    return chunks
