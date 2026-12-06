"""Validated text extraction for supported resume formats."""

from io import BytesIO

import fitz
from docx import Document
from docx.opc.exceptions import PackageNotFoundError

MAX_RESUME_SIZE_BYTES = 5 * 1024 * 1024
SUPPORTED_EXTENSIONS = {".pdf", ".docx"}


class ResumeParseError(ValueError):
    """Raised when a supported resume cannot be read."""


class ResumeTooLargeError(ResumeParseError):
    """Raised when a resume exceeds the configured upload limit."""


class UnsupportedResumeTypeError(ResumeParseError):
    """Raised when a resume is not a PDF or DOCX file."""


def extract_resume_text(filename: str, content: bytes) -> str:
    """Extract text from a PDF or DOCX file no larger than 5 MiB."""
    extension = filename.lower().rsplit(".", maxsplit=1)
    suffix = f".{extension[-1]}" if len(extension) == 2 else ""
    if suffix not in SUPPORTED_EXTENSIONS:
        raise UnsupportedResumeTypeError("Only PDF and DOCX resumes are accepted.")
    if len(content) > MAX_RESUME_SIZE_BYTES:
        raise ResumeTooLargeError("Resume files must be no larger than 5 MB.")
    if not content:
        raise ResumeParseError("The uploaded resume is empty.")

    try:
        if suffix == ".pdf":
            with fitz.open(stream=content, filetype="pdf") as document:
                return "\n".join(page.get_text() for page in document)
        document = Document(BytesIO(content))
        paragraphs = [paragraph.text for paragraph in document.paragraphs]
        table_rows = [
            cell.text
            for table in document.tables
            for row in table.rows
            for cell in row.cells
        ]
        return "\n".join((*paragraphs, *table_rows))
    except (fitz.FileDataError, fitz.EmptyFileError, PackageNotFoundError, OSError) as error:
        raise ResumeParseError("The uploaded resume could not be parsed.") from error
