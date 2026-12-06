"""Tests for resume text normalization and sensitive-content filtering."""

from app.preprocessing import normalize_text, sanitize_resume_text


def test_normalizes_whitespace_and_removes_contact_details() -> None:
    assert normalize_text("Python   dev\nperson@example.com") == "Python dev"


def test_excludes_resume_identity_header_and_labeled_sensitive_fields() -> None:
    text = (
        "Candidate Example\nperson@example.com\n"
        "Professional Summary\nPython engineer\nAge: 35\n"
        "Experience\nBuilt machine-learning pipelines"
    )

    sanitized = sanitize_resume_text(text)

    assert "Candidate Example" not in sanitized
    assert "person@example.com" not in sanitized
    assert "Age" not in sanitized
    assert "Python engineer" in sanitized
