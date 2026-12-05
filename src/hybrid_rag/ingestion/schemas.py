"""Pydantic schemas for parsed document pages and clause-aware chunks."""

from pydantic import BaseModel, Field, field_validator


class ParsedPage(BaseModel):
    """A single page extracted from a PDF or text document."""

    doc_id: str = Field(..., min_length=1, description="Unique document identifier")
    page_num: int = Field(..., ge=1, description="1-based page number")
    markdown: str = Field(..., description="Page content formatted as Markdown")


class ClauseChunk(BaseModel):
    """A single clause-aware chunk with strict provenance metadata."""

    chunk_id: str = Field(..., min_length=1, description="Deterministic unique chunk ID")
    doc_id: str = Field(..., min_length=1, description="Source document identifier")
    section_title: str = Field(..., min_length=1, description="Detected section/clause heading")
    page_num: int = Field(..., ge=1, description="1-based source page number")
    text: str = Field(..., min_length=1, description="Clause text content")

    @field_validator("text", "section_title", "doc_id", "chunk_id")
    @classmethod
    def must_not_be_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Field must not be empty or whitespace-only")
        return stripped
