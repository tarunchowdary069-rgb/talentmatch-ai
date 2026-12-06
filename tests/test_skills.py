"""Tests for canonical, explainable phrase-based skill extraction."""

from app.skills import extract_skills


def test_extracts_canonical_skills_from_case_insensitive_aliases() -> None:
    taxonomy = [
        {"name": "Machine Learning", "aliases": ["ML"]},
        {"name": "Python", "aliases": ["Python 3"]},
    ]

    assert extract_skills("Experience with ml and PYTHON 3", taxonomy) == [
        "Machine Learning",
        "Python",
    ]


def test_does_not_match_partial_skill_words() -> None:
    taxonomy = [{"name": "Go", "aliases": []}]

    assert extract_skills("Good communication skills", taxonomy) == []
