"""Tests for resume format and size validation."""

from io import BytesIO

import pytest
from docx import Document

from app.parsers import (
    MAX_RESUME_SIZE_BYTES,
    ResumeTooLargeError,
    UnsupportedResumeTypeError,
    extract_resume_text,
)


def test_extracts_docx_paragraph_text() -> None:
    document = Document()
    document.add_paragraph("Python and machine learning")
    buffer = BytesIO()
    document.save(buffer)

    assert "Python and machine learning" in extract_resume_text(
        "resume.docx", buffer.getvalue()
    )


def test_rejects_non_pdf_and_non_docx() -> None:
    with pytest.raises(UnsupportedResumeTypeError):
        extract_resume_text("resume.txt", b"not a resume")


def test_rejects_resume_over_five_megabytes() -> None:
    with pytest.raises(ResumeTooLargeError):
        extract_resume_text("resume.pdf", b"x" * (MAX_RESUME_SIZE_BYTES + 1))
