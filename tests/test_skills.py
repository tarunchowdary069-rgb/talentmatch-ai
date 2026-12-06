"""Tests for taxonomy-backed, explainable skill extraction."""

import json
from pathlib import Path

import pytest

from app.skills import (
    DEFAULT_TAXONOMY_PATH,
    SKILL_CATEGORIES,
    SkillExtractionError,
    SkillExtractor,
    categorize_skills,
    extract_skills,
    load_taxonomy,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("powerbi power-bi Power BI", ["Power BI"]),
        ("sklearn scikit learn scikit-learn", ["scikit-learn"]),
        ("NLP natural language processing", ["Natural Language Processing"]),
        ("postgres PostgreSQL", ["PostgreSQL"]),
        ("nodejs Node.js", ["Node.js"]),
        ("dotnet .NET", [".NET"]),
        ("ms excel Microsoft Excel", ["Microsoft Excel"]),
    ],
)
def test_extracts_canonical_skills_from_aliases(
    text: str, expected: list[str]
) -> None:
    assert extract_skills(text) == expected


def test_matches_multi_word_skills() -> None:
    text = (
        "Machine learning, natural language processing, business analysis, "
        "project management, and power bi."
    )

    assert extract_skills(text) == [
        "Business Analysis",
        "Machine Learning",
        "Natural Language Processing",
        "Power BI",
        "Project Management",
    ]


def test_returns_sorted_unique_skills_when_repeated() -> None:
    assert extract_skills("Python, PYTHON, Python 3 and python") == ["Python"]


def test_matches_case_insensitively() -> None:
    assert extract_skills("POWER BI and SCiKit-LeaRN") == [
        "Power BI",
        "scikit-learn",
    ]


def test_matches_punctuation_based_skill_names() -> None:
    assert extract_skills("C++, C#, .NET, and Node.js") == [
        ".NET",
        "C#",
        "C++",
        "Node.js",
    ]


def test_avoids_single_letter_and_substring_false_positives() -> None:
    assert extract_skills("programming RStudio CSharp SQLAlchemy MySQLdb") == []


def test_matches_r_only_as_a_standalone_skill_token() -> None:
    assert extract_skills("R programming and RStudio") == ["R"]


def test_does_not_match_sql_inside_unrelated_longer_strings() -> None:
    assert extract_skills("SQLAlchemy, NoSQL, and PostgreSQL") == ["PostgreSQL"]


def test_rejects_blank_input_safely() -> None:
    with pytest.raises(SkillExtractionError, match="must not be blank"):
        extract_skills(" \t\n")


def test_categorizes_canonical_skills() -> None:
    grouped = categorize_skills(
        ["Python", "Power BI", "PostgreSQL", "Machine Learning", "Power BI"]
    )

    assert list(grouped) == list(SKILL_CATEGORIES)
    assert grouped["programming"] == ["Python"]
    assert grouped["databases"] == ["PostgreSQL"]
    assert grouped["analytics_and_bi"] == ["Power BI"]
    assert grouped["machine_learning"] == ["Machine Learning"]
    assert all(
        grouped[category] == []
        for category in SKILL_CATEGORIES
        if category not in {
            "programming",
            "databases",
            "analytics_and_bi",
            "machine_learning",
        }
    )


def test_categorizes_alias_as_canonical_skill() -> None:
    grouped = categorize_skills(["sklearn", "powerbi"])

    assert grouped["machine_learning"] == ["scikit-learn"]
    assert grouped["analytics_and_bi"] == ["Power BI"]


def test_taxonomy_contains_all_required_categories_and_at_least_sixty_skills() -> None:
    taxonomy = load_taxonomy()

    assert len(taxonomy) >= 60
    assert {entry["category"] for entry in taxonomy} == set(SKILL_CATEGORIES)


def test_default_taxonomy_is_loaded_from_project_root(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)

    extractor = SkillExtractor()

    assert DEFAULT_TAXONOMY_PATH.is_absolute()
    assert extractor.extract("Power BI") == ["Power BI"]


def test_taxonomy_json_is_valid() -> None:
    with DEFAULT_TAXONOMY_PATH.open(encoding="utf-8") as taxonomy_file:
        assert isinstance(json.load(taxonomy_file), list)
