"""Tests for deterministic and explainable candidate ranking."""

import pytest

from app.ranking import RankingError, rank_candidates
from app.schemas import CandidateDocument


def _candidate(candidate_id: str, text: str) -> CandidateDocument:
    """Create a candidate input with an intentionally untrusted external ID."""
    return CandidateDocument(candidate_id=candidate_id, text=text)


def test_perfect_match_scores_one_hundred() -> None:
    result = rank_candidates(
        "Skills\nPython machine learning SQL",
        [_candidate("external-name-or-filename", "Skills\nPython machine learning SQL")],
    )

    candidate = result.candidates[0]
    assert candidate.candidate_id == "CAND-001"
    assert candidate.rank == 1
    assert candidate.final_score == 100
    assert candidate.text_similarity == 100
    assert candidate.skill_coverage == 100
    assert candidate.review_required is True


def test_partial_match_reports_skill_coverage_and_missing_skills() -> None:
    result = rank_candidates(
        "Python SQL machine learning",
        [_candidate("external-001", "Skills\nPython SQL")],
    )

    candidate = result.candidates[0]
    assert candidate.skill_coverage == pytest.approx(200 / 3)
    assert candidate.matched_skills == ["Python", "SQL"]
    assert candidate.missing_skills == ["Machine Learning"]
    assert 0 < candidate.final_score < 100


def test_irrelevant_resume_has_zero_similarity_and_skill_coverage() -> None:
    result = rank_candidates(
        "Python machine learning SQL",
        [_candidate("external-001", "Skills\nDocker Kubernetes support")],
    )

    candidate = result.candidates[0]
    assert candidate.text_similarity == 0
    assert candidate.skill_coverage == 0
    assert candidate.final_score == 0


def test_no_job_skills_sets_zero_coverage_and_adds_warning() -> None:
    result = rank_candidates(
        "Seeking an experienced and dedicated professional",
        [_candidate("external-001", "Skills\nDocker containers")],
    )

    assert result.candidates[0].skill_coverage == 0
    assert result.candidates[0].matched_skills == []
    assert result.candidates[0].missing_skills == []
    assert any("No required skills" in warning for warning in result.warnings)


def test_duplicate_skill_mentions_are_counted_once() -> None:
    result = rank_candidates(
        "Python SQL",
        [
            _candidate(
                "external-001",
                "Skills\nPython Python 3 SQL SQL Structured Query Language",
            )
        ],
    )

    candidate = result.candidates[0]
    assert candidate.skill_coverage == 100
    assert candidate.matched_skills == ["Python", "SQL"]
    assert candidate.candidate_skills == ["Python", "SQL"]


def test_exact_ties_preserve_upload_order() -> None:
    result = rank_candidates(
        "Python machine learning",
        [
            _candidate("second-party-id", "Skills\nPython machine learning"),
            _candidate("first-party-id", "Skills\nPython machine learning"),
        ],
    )

    assert [candidate.candidate_id for candidate in result.candidates] == [
        "CAND-001",
        "CAND-002",
    ]
    assert [candidate.rank for candidate in result.candidates] == [1, 2]


def test_identical_input_produces_deterministic_results() -> None:
    job = "Python and SQL"
    candidates = [
        _candidate("external-001", "Skills\nPython SQL"),
        _candidate("external-002", "Skills\nPython"),
    ]

    assert rank_candidates(job, candidates) == rank_candidates(job, candidates)


def test_all_score_components_are_clamped_to_zero_to_one_hundred() -> None:
    result = rank_candidates(
        "Python machine learning",
        [
            _candidate("external-001", "Skills\nPython machine learning"),
            _candidate("external-002", "Skills\nDocker"),
        ],
    )

    for candidate in result.candidates:
        assert 0 <= candidate.final_score <= 100
        assert 0 <= candidate.text_similarity <= 100
        assert 0 <= candidate.skill_coverage <= 100


@pytest.mark.parametrize("job_description", ["", "  \t\n"])
def test_rejects_empty_job_description(job_description: str) -> None:
    with pytest.raises(RankingError, match="job description must not be blank"):
        rank_candidates(
            job_description,
            [_candidate("external-001", "Skills\nPython")],
        )


def test_rejects_empty_candidate_collection() -> None:
    with pytest.raises(RankingError, match="At least one candidate"):
        rank_candidates("Python developer", [])


def test_candidate_names_and_filenames_do_not_affect_scores_or_ids() -> None:
    resume_text = "Skills\nPython and SQL"
    first = rank_candidates(
        "Python and SQL",
        [_candidate("Alice_Resume.pdf", resume_text)],
    ).candidates[0]
    second = rank_candidates(
        "Python and SQL",
        [_candidate("Bob_Resume.docx", resume_text)],
    ).candidates[0]

    assert first.candidate_id == second.candidate_id == "CAND-001"
    assert first.final_score == second.final_score
    assert first.text_similarity == second.text_similarity
    assert first.skill_coverage == second.skill_coverage
