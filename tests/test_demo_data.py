"""Tests for the deterministic, artificial resume demonstration dataset."""

import re
from pathlib import Path

from app.parsers import extract_resume_text
from data.generate_synthetic_resumes import (
    DEFAULT_OUTPUT_DIRECTORY,
    generate_resumes,
)

EXPECTED_IDS = tuple(f"CAND-{index:03d}" for index in range(1, 7))
REQUIRED_SECTIONS = (
    "summary",
    "skills",
    "experience",
    "education",
    "projects",
    "certifications",
)
_EMAIL_PATTERN = re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b")
_PHONE_PATTERN = re.compile(r"(?<!\w)\+?\d[\d().\-\s]{5,}\d(?!\w)")
_STREET_ADDRESS_PATTERN = re.compile(
    r"\b\d{1,5}\s+[A-Za-z][A-Za-z .'-]{1,30}\s+"
    r"(?:street|st\.|road|rd\.|avenue|ave\.|boulevard|blvd\.)\b",
    re.IGNORECASE,
)
_PROTECTED_ATTRIBUTE_PATTERN = re.compile(
    r"\b(?:age|gender|nationality|religion|disability|marital\s+status|"
    r"race|ethnicity|photograph|date\s+of\s+birth)\b",
    re.IGNORECASE,
)


def _read_resume(path: Path) -> str:
    """Parse a generated DOCX using the same in-memory parser as the app."""
    return extract_resume_text(path.name, path.read_bytes())


def test_generator_creates_six_deterministically_named_docx_files(
    tmp_path: Path,
) -> None:
    generated = generate_resumes(tmp_path)

    assert [path.name for path in generated] == [
        f"{candidate_id}.docx" for candidate_id in EXPECTED_IDS
    ]
    assert len(list(tmp_path.glob("*.docx"))) == 6


def test_generated_resumes_are_parseable_and_have_meaningful_sections(
    tmp_path: Path,
) -> None:
    generated = generate_resumes(tmp_path)

    for path in generated:
        text = _read_resume(path)
        assert len(text) > 250
        assert all(section in text.casefold() for section in REQUIRED_SECTIONS)
        assert path.stem in text


def test_committed_demo_dataset_contains_six_parseable_resumes() -> None:
    paths = sorted(DEFAULT_OUTPUT_DIRECTORY.glob("*.docx"))

    assert [path.stem for path in paths] == list(EXPECTED_IDS)
    assert all(len(_read_resume(path)) > 250 for path in paths)


def test_generation_is_content_deterministic(tmp_path: Path) -> None:
    first_generation = generate_resumes(tmp_path)
    first_text = [_read_resume(path) for path in first_generation]
    second_generation = generate_resumes(tmp_path)
    second_text = [_read_resume(path) for path in second_generation]

    assert first_text == second_text


def test_demo_resumes_contain_no_obvious_personal_identifiers() -> None:
    for path in sorted(DEFAULT_OUTPUT_DIRECTORY.glob("*.docx")):
        text = _read_resume(path)

        assert _EMAIL_PATTERN.search(text) is None
        assert _PHONE_PATTERN.search(text) is None
        assert _STREET_ADDRESS_PATTERN.search(text) is None
        assert _PROTECTED_ATTRIBUTE_PATTERN.search(text) is None
