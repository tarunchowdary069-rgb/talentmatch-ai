"""In-memory text extraction for supported resume formats."""

import re
from io import BytesIO
from zipfile import BadZipFile

import pymupdf
from docx import Document
from docx.opc.exceptions import PackageNotFoundError
from lxml.etree import XMLSyntaxError

MAX_RESUME_SIZE_BYTES = 5 * 1024 * 1024
SUPPORTED_EXTENSIONS = {".pdf", ".docx"}


class ResumeParsingError(ValueError):
    """Raised when an uploaded resume cannot be safely parsed."""


class ResumeParseError(ResumeParsingError):
    """Backward-compatible base for resume parsing errors."""


class ResumeTooLargeError(ResumeParseError):
    """Raised when an uploaded resume exceeds the size limit."""


class UnsupportedResumeTypeError(ResumeParseError):
    """Raised when an uploaded resume has an unsupported extension."""


def _normalize_extracted_text(text: str) -> str:
    """Collapse repeated spaces and blank lines while preserving line breaks."""
    lines = [" ".join(line.split()) for line in text.splitlines()]
    nonempty_lines = [line for line in lines if line]
    return re.sub(r"\n{2,}", "\n", "\n".join(nonempty_lines)).strip()


def _extract_pdf_text(content: bytes) -> str:
    """Extract text from a PDF held entirely in memory."""
    try:
        with pymupdf.open(stream=content, filetype="pdf") as document:
            return "\n".join(page.get_text("text") for page in document)
    except (
        pymupdf.FileDataError,
        pymupdf.EmptyFileError,
        OSError,
        RuntimeError,
        ValueError,
    ):
        raise ResumeParseError("The PDF file is corrupted or could not be read.") from None


def _extract_docx_text(content: bytes) -> str:
    """Extract paragraphs and table content from an in-memory DOCX document."""
    try:
        document = Document(BytesIO(content))
        paragraphs = [paragraph.text for paragraph in document.paragraphs]
        rows = [
            " | ".join(cell.text for cell in row.cells)
            for table in document.tables
            for row in table.rows
        ]
    except (
        BadZipFile,
        KeyError,
        OSError,
        PackageNotFoundError,
        ValueError,
        XMLSyntaxError,
    ):
        raise ResumeParseError("The DOCX file is corrupted or could not be read.") from None
    return "\n".join((*paragraphs, *rows))


def extract_resume_text(filename: str, content: bytes) -> str:
    """Extract normalized text from an in-memory PDF or DOCX resume.

    Files larger than 5 MiB, empty files, corrupted documents, and documents
    without alphanumeric text are rejected. No uploaded content is written to
    disk or executed.
    """
    suffix = f".{filename.rsplit('.', maxsplit=1)[-1].lower()}" if "." in filename else ""
    if suffix not in SUPPORTED_EXTENSIONS:
        raise UnsupportedResumeTypeError("Only PDF and DOCX resumes are accepted.")
    if not content:
        raise ResumeParseError("The uploaded resume is empty.")
    if len(content) > MAX_RESUME_SIZE_BYTES:
        raise ResumeTooLargeError("Resume files must be no larger than 5 MB.")

    extracted_text = (
        _extract_pdf_text(content)
        if suffix == ".pdf"
        else _extract_docx_text(content)
    )
    normalized_text = _normalize_extracted_text(extracted_text)
    if not any(character.isalnum() for character in normalized_text):
        raise ResumeParseError("The document contains no extractable text.")
    return normalized_text
