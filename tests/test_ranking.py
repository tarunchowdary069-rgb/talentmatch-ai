"""Tests for weighted candidate ranking and score bounds."""

import pytest

from app.ranking import RankingError, rank_candidates
from app.schemas import CandidateDocument


def test_ranks_with_explainable_skills_and_bounded_score() -> None:
    result = rank_candidates(
        "Python machine learning with SQL",
        [
            CandidateDocument(
                candidate_id="generated-001",
                text="Experience\nPython machine learning and SQL",
            ),
            CandidateDocument(
                candidate_id="generated-002",
                text="Experience\nPython reporting",
            ),
        ],
    )

    assert result.candidates[0].candidate_id == "generated-001"
    assert 0 <= result.candidates[0].score <= 100
    assert result.candidates[0].matched_required_skills == [
        "Machine Learning",
        "Python",
        "SQL",
    ]
    assert result.candidates[1].missing_required_skills
    assert all(candidate.requires_human_review for candidate in result.candidates)


def test_rejects_duplicate_candidate_ids() -> None:
    duplicate_candidates = [
        CandidateDocument(candidate_id="same", text="Experience\nPython"),
        CandidateDocument(candidate_id="same", text="Experience\nSQL"),
    ]

    with pytest.raises(RankingError, match="unique"):
        rank_candidates("Python developer", duplicate_candidates)


def test_non_skill_resume_content_does_not_change_score() -> None:
    result = rank_candidates(
        "Python engineer",
        [
            CandidateDocument(
                candidate_id="generated-001",
                text="Experience\nPython\nPrior role: Person Alpha",
            ),
            CandidateDocument(
                candidate_id="generated-002",
                text="Experience\nPython\nPrior role: Person Beta",
            ),
        ],
    )

    assert result.candidates[0].score == result.candidates[1].score
