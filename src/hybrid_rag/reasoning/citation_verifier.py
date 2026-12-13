"""Deterministic Post-Generation Citation Verifier for Phase 5."""

from __future__ import annotations

import re

from hybrid_rag.reasoning.schemas import (
    CitationVerificationResult,
    LLMRiskOutput,
    QuotedSpan,
)
from hybrid_rag.retrieval.baseline import SearchResult

DEFAULT_VERIFICATION_TOP_K = 5
_INLINE_QUOTE_RE = re.compile(r'["“]([^"”]{15,})["”]')


def normalize_for_matching(text: str) -> str:
    """Normalize whitespace, typographic quotes, and case for deterministic substring checks."""
    normalized = (
        text.replace("\u00a0", " ")
        .replace("“", '"')
        .replace("”", '"')
        .replace("„", '"')
        .replace("‟", '"')
        .replace("‘", "'")
        .replace("’", "'")
        .replace("‚", "'")
        .replace("‛", "'")
    )
    return " ".join(normalized.split()).casefold()


def extract_inline_quotes(explanation: str, min_length: int = 15) -> list[str]:
    """Extract double-quoted spans from an explanation string."""
    quotes: list[str] = []
    for match in _INLINE_QUOTE_RE.finditer(explanation):
        candidate = match.group(1).strip()
        if len(candidate) >= min_length:
            quotes.append(candidate)
    return quotes


def verify_citations(
    llm_output: LLMRiskOutput,
    retrieved_chunks: list[SearchResult],
    top_k: int = DEFAULT_VERIFICATION_TOP_K,
    check_inline_quotes: bool = True,
) -> CitationVerificationResult:
    """Verify that every cited chunk_id and quoted span exists in the Top-K retrieved chunks."""
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    top_chunks = retrieved_chunks[:top_k]
    top_chunks_by_id = {chunk.chunk_id: chunk for chunk in top_chunks}
    normalized_texts_by_id = {
        chunk.chunk_id: normalize_for_matching(chunk.text) for chunk in top_chunks
    }

    verified_chunk_ids: list[str] = []
    seen_verified_ids: set[str] = set()
    ungrounded_chunk_ids: list[str] = []
    seen_ungrounded_ids: set[str] = set()
    flags: list[str] = []

    for cid in llm_output.cited_chunk_ids:
        if cid in top_chunks_by_id:
            if cid not in seen_verified_ids:
                verified_chunk_ids.append(cid)
                seen_verified_ids.add(cid)
        else:
            if cid not in seen_ungrounded_ids:
                ungrounded_chunk_ids.append(cid)
                seen_ungrounded_ids.add(cid)
                flags.append(
                    f"Cited chunk_id '{cid}' was not found in the Top-{top_k} retrieved chunks."
                )

    verified_spans: list[QuotedSpan] = []
    ungrounded_spans: list[QuotedSpan] = []

    for span in llm_output.cited_spans:
        norm_quote = normalize_for_matching(span.quote)
        if span.chunk_id not in top_chunks_by_id:
            ungrounded_spans.append(span)
            flags.append(
                f"Quoted span references ungrounded chunk_id '{span.chunk_id}'."
            )
            continue

        chunk_norm_text = normalized_texts_by_id[span.chunk_id]
        if not norm_quote or norm_quote not in chunk_norm_text:
            ungrounded_spans.append(span)
            flags.append(
                f"Quoted span not found verbatim in chunk '{span.chunk_id}': {span.quote!r}."
            )
            continue

        verified_spans.append(span)

    ungrounded_inline_quotes: list[str] = []
    if check_inline_quotes:
        all_norm_texts = list(normalized_texts_by_id.values())
        for inline_quote in extract_inline_quotes(llm_output.explanation):
            norm_inline = normalize_for_matching(inline_quote)
            if not any(norm_inline in chunk_text for chunk_text in all_norm_texts):
                ungrounded_inline_quotes.append(inline_quote)
                flags.append(
                    f"Inline quote in explanation not found in Top-{top_k} chunks: {inline_quote!r}."
                )

    if (
        llm_output.verdict in ("Entailment", "Contradiction")
        and not verified_chunk_ids
        and not verified_spans
    ):
        flags.append(
            f"Verdict '{llm_output.verdict}' has no verified supporting citations in Top-{top_k} chunks."
        )

    is_verified = (
        not ungrounded_chunk_ids
        and not ungrounded_spans
        and not ungrounded_inline_quotes
        and not (
            llm_output.verdict in ("Entailment", "Contradiction")
            and not verified_chunk_ids
            and not verified_spans
        )
    )

    return CitationVerificationResult(
        is_verified=is_verified,
        top_k_checked=top_k,
        verified_chunk_ids=verified_chunk_ids,
        ungrounded_chunk_ids=ungrounded_chunk_ids,
        verified_spans=verified_spans,
        ungrounded_spans=ungrounded_spans,
        ungrounded_inline_quotes=ungrounded_inline_quotes,
        flags=flags,
    )
