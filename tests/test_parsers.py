"""Tests for in-memory PDF and DOCX resume parsing."""

from io import BytesIO

import pymupdf
import pytest
from docx import Document

from app.parsers import (
    MAX_RESUME_SIZE_BYTES,
    ResumeParsingError,
    ResumeTooLargeError,
    UnsupportedResumeTypeError,
    extract_resume_text,
)


def _make_pdf(text: str | None = "Python and machine learning") -> bytes:
    """Create a valid PDF with optional extractable page text in memory."""
    with pymupdf.open() as document:
        page = document.new_page()
        if text is not None:
            page.insert_text((72, 72), text)
        return document.tobytes()


def _make_docx(text: str = "Python and machine learning") -> bytes:
    """Create a valid DOCX with paragraph text in memory."""
    document = Document()
    document.add_paragraph(text)
    buffer = BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def test_extracts_valid_pdf() -> None:
    extracted = extract_resume_text("resume.pdf", _make_pdf())

    assert "Python and machine learning" in extracted


def test_extracts_valid_docx() -> None:
    extracted = extract_resume_text("resume.docx", _make_docx())

    assert "Python and machine learning" in extracted


def test_accepts_uppercase_extension() -> None:
    extracted = extract_resume_text("RESUME.DOCX", _make_docx("Uppercase extension"))

    assert extracted == "Uppercase extension"


def test_rejects_unsupported_extension() -> None:
    with pytest.raises(UnsupportedResumeTypeError, match="Only PDF and DOCX"):
        extract_resume_text("resume.txt", b"resume contents")


def test_rejects_empty_file() -> None:
    with pytest.raises(ResumeParsingError, match="empty"):
        extract_resume_text("resume.pdf", b"")


def test_rejects_file_over_five_megabytes() -> None:
    oversized_content = b"x" * (MAX_RESUME_SIZE_BYTES + 1)

    with pytest.raises(ResumeTooLargeError, match="5 MB"):
        extract_resume_text("resume.pdf", oversized_content)


def test_rejects_corrupted_pdf() -> None:
    with pytest.raises(ResumeParsingError, match="PDF file is corrupted"):
        extract_resume_text("resume.pdf", b"not a valid PDF")


def test_rejects_corrupted_docx() -> None:
    with pytest.raises(ResumeParsingError, match="DOCX file is corrupted"):
        extract_resume_text("resume.docx", b"not a valid DOCX")


def test_rejects_pdf_without_extractable_text() -> None:
    with pytest.raises(ResumeParsingError, match="no extractable text"):
        extract_resume_text("resume.pdf", _make_pdf(text=None))


def test_normalizes_spaces_and_preserves_section_lines() -> None:
    extracted = extract_resume_text(
        "resume.docx",
        _make_docx("Skills     Python\n\nExperience    machine learning"),
    )

    assert extracted == "Skills Python\nExperience machine learning"
