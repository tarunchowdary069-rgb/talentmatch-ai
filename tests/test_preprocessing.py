"""Tests for deterministic text and skill-name preprocessing."""

import pytest

from app.preprocessing import (
    TextPreprocessingError,
    normalize_skill_name,
    preprocess_text,
    sanitize_resume_text,
)


@pytest.mark.parametrize("text", ["", "   \t\n"])
def test_rejects_blank_input(text: str) -> None:
    with pytest.raises(TextPreprocessingError, match="must not be blank"):
        preprocess_text(text)


@pytest.mark.parametrize("value", [None, 42, ["resume"]])
def test_rejects_non_string_input(value: object) -> None:
    with pytest.raises(TextPreprocessingError, match="must be a string"):
        preprocess_text(value)  # type: ignore[arg-type]


def test_normalizes_unicode_with_nfkc() -> None:
    assert preprocess_text("ＰＹＴＨＯＮ") == "python"


def test_normalizes_repeated_whitespace_and_blank_lines() -> None:
    assert preprocess_text("Skills\t  EXPERIENCE\n\n\nprojects") == (
        "skills experience\n\nprojects"
    )


def test_removes_html_tags_and_script_content() -> None:
    text = "<p>Skills</p><script>alert('unsafe')</script><div>Python</div>"

    result = preprocess_text(text)

    assert result == "skills python"
    assert "<" not in result
    assert "unsafe" not in result


def test_masks_email_address() -> None:
    assert preprocess_text("Contact: Person.Name@example.com") == "contact: [email]"


def test_masks_phone_number() -> None:
    assert preprocess_text("Call +1 (415) 555-2671 today") == "call [phone] today"


def test_masks_url_and_preserves_trailing_punctuation() -> None:
    assert preprocess_text("Portfolio: https://example.com/path.") == (
        "portfolio: [url]."
    )


def test_preserves_technical_tokens_and_multi_word_skills() -> None:
    result = preprocess_text(
        "C++ C# .NET Node.js React.js Power BI scikit-learn "
        "machine learning natural language processing"
    )

    for token in (
        "c++",
        "c#",
        ".net",
        "node.js",
        "react.js",
        "power bi",
        "scikit-learn",
        "machine learning",
        "natural language processing",
    ):
        assert token in result


@pytest.mark.parametrize(
    ("alias", "canonical"),
    [
        ("powerbi", "power bi"),
        ("power-bi", "power bi"),
        ("sklearn", "scikit-learn"),
        ("scikit learn", "scikit-learn"),
        ("nlp", "natural language processing"),
        ("postgres", "postgresql"),
        ("nodejs", "node.js"),
        ("dotnet", ".net"),
    ],
)
def test_normalizes_skill_aliases(alias: str, canonical: str) -> None:
    assert normalize_skill_name(alias) == canonical


def test_output_is_deterministic() -> None:
    text = "Skills\nPython\tand C++\nContact: user@example.com"

    assert preprocess_text(text) == preprocess_text(text)


def test_resume_sanitization_still_excludes_identity_header() -> None:
    text = (
        "Candidate Example\nperson@example.com\n"
        "Professional Summary\nPython engineer\nAge: 35"
    )

    sanitized = sanitize_resume_text(text)

    assert "candidate example" not in sanitized
    assert "person@example.com" not in sanitized
    assert "age" not in sanitized
    assert "python engineer" in sanitized
