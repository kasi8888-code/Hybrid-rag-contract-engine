"""Unit tests for PyMuPDF parsing and clause-aware chunking."""

import tempfile
import unittest
from pathlib import Path

import pymupdf
from pydantic import ValidationError

from hybrid_rag.ingestion.chunker import chunk_pages, detect_heading
from hybrid_rag.ingestion.pdf_parser import parse_pdf
from hybrid_rag.ingestion.schemas import ClauseChunk, ParsedPage


class TestClauseChunker(unittest.TestCase):
    def test_detect_heading_variants(self) -> None:
        self.assertEqual(detect_heading("## 4.1 Limitation of Liability"), "4.1 Limitation of Liability")
        self.assertEqual(detect_heading("ARTICLE II: TERM AND TERMINATION"), "ARTICLE II: TERM AND TERMINATION")
        self.assertEqual(detect_heading("4.1 Indemnification."), "4.1 Indemnification")
        self.assertEqual(detect_heading("CONFIDENTIALITY"), "CONFIDENTIALITY")
        self.assertIsNone(detect_heading("This is a normal body sentence in a contract."))

    def test_chunk_pages_preserves_section_and_page(self) -> None:
        pages = [
            ParsedPage(
                doc_id="contract_01",
                page_num=1,
                markdown=(
                    "## 1. Definitions\n"
                    "Confidential Information means any non-public business or technical data.\n\n"
                    "## 2. Indemnification\n"
                    "Vendor shall indemnify Customer against all third-party IP claims."
                ),
            ),
            ParsedPage(
                doc_id="contract_01",
                page_num=2,
                markdown=(
                    "## 3. Limitation of Liability\n"
                    "Neither party shall be liable for indirect or consequential damages."
                ),
            ),
        ]

        chunks = chunk_pages(pages, max_chars=500, overlap_chars=50)
        self.assertEqual(len(chunks), 3)
        self.assertEqual(chunks[0].section_title, "1. Definitions")
        self.assertEqual(chunks[0].page_num, 1)
        self.assertEqual(chunks[1].section_title, "2. Indemnification")
        self.assertEqual(chunks[1].page_num, 1)
        self.assertEqual(chunks[2].section_title, "3. Limitation of Liability")
        self.assertEqual(chunks[2].page_num, 2)

    def test_oversized_clause_uses_overlap_fallback(self) -> None:
        long_body = " ".join(["obligation"] * 120)
        pages = [
            ParsedPage(
                doc_id="contract_02",
                page_num=3,
                markdown=f"Section 5.1 Payment Terms\n{long_body}",
            )
        ]

        chunks = chunk_pages(pages, max_chars=300, overlap_chars=50)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(len(chunk.text), 300)
            self.assertEqual(chunk.section_title, "Section 5.1 Payment Terms")
            self.assertEqual(chunk.page_num, 3)

    def test_pydantic_rejects_blank_text(self) -> None:
        with self.assertRaises(ValidationError):
            ClauseChunk(
                chunk_id="c1",
                doc_id="d1",
                section_title="Section 1",
                page_num=1,
                text="   ",
            )

    def test_parse_pdf_preserves_page_numbers(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            pdf_path = Path(tmpdir) / "sample.pdf"
            doc = pymupdf.open()
            page1 = doc.new_page()
            page1.insert_text((72, 72), "1. Definitions\nVendor means Acme Corp.")
            page2 = doc.new_page()
            page2.insert_text((72, 72), "2. Termination\nEither party may terminate for cause.")
            doc.save(pdf_path)
            doc.close()

            parsed = parse_pdf(pdf_path)
            self.assertEqual(len(parsed), 2)
            self.assertEqual(parsed[0].page_num, 1)
            self.assertEqual(parsed[1].page_num, 2)
            self.assertIn("Definitions", parsed[0].markdown)
            self.assertIn("Termination", parsed[1].markdown)


if __name__ == "__main__":
    unittest.main()
