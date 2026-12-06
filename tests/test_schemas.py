"""Tests for validated TalentMatch AI API schemas."""

from copy import deepcopy

import pytest
from pydantic import ValidationError

from app.schemas import (
    CandidateDocument,
    CandidateRankingResponse,
    ErrorResponse,
    ExtractedResumeResponse,
    HealthResponse,
    RankingResponse,
)


def _candidate_payload() -> dict[str, object]:
    """Return a valid ranking candidate payload for boundary tests."""
    return {
        "candidate_id": "CAND-001",
        "rank": 1,
        "filename": "resume-001.pdf",
        "final_score": 82.5,
        "text_similarity": 80.0,
        "skill_coverage": 88.0,
        "matched_skills": ["Python", "SQL"],
        "missing_skills": ["Machine Learning"],
        "candidate_skills": ["Machine Learning", "Python", "SQL"],
        "review_required": True,
    }


def _ranking_payload() -> dict[str, object]:
    """Return a valid ranking response payload."""
    return {
        "job_skills": ["Python", "SQL"],
        "warnings": [],
        "ranking": [CandidateRankingResponse(**_candidate_payload())],
        "methodology": "70% TF-IDF similarity and 30% required-skill coverage.",
    }


def test_valid_models_are_constructible() -> None:
    assert HealthResponse(status="ok").status == "ok"
    assert CandidateDocument(candidate_id="upload-001", text="Python experience")
    extracted = ExtractedResumeResponse(
        candidate_id="CAND-001",
        filename="resume-001.docx",
        extracted_text="Skills: Python, SQL",
        extracted_skills=["Python", "SQL"],
    )
    assert extracted.extracted_skills == ["Python", "SQL"]
    assert CandidateRankingResponse(**_candidate_payload()).review_required
    ranking = RankingResponse(**_ranking_payload())
    assert ranking.human_review_required is True
    assert ErrorResponse(error="invalid_resume", message="The document could not be parsed.")


@pytest.mark.parametrize("rank", [0, -1])
def test_rejects_rank_below_one(rank: int) -> None:
    payload = _candidate_payload()
    payload["rank"] = rank

    with pytest.raises(ValidationError):
        CandidateRankingResponse(**payload)


@pytest.mark.parametrize(
    ("field", "score"),
    [
        ("final_score", -0.01),
        ("final_score", 100.01),
        ("text_similarity", -0.01),
        ("text_similarity", 100.01),
        ("skill_coverage", -0.01),
        ("skill_coverage", 100.01),
    ],
)
def test_rejects_scores_outside_zero_to_one_hundred(field: str, score: float) -> None:
    payload = _candidate_payload()
    payload[field] = score

    with pytest.raises(ValidationError):
        CandidateRankingResponse(**payload)


@pytest.mark.parametrize(
    ("field", "score"),
    [
        ("final_score", 0),
        ("final_score", 100),
        ("text_similarity", 0),
        ("text_similarity", 100),
        ("skill_coverage", 0),
        ("skill_coverage", 100),
    ],
)
def test_accepts_score_boundaries(field: str, score: int) -> None:
    payload = _candidate_payload()
    payload[field] = score

    assert getattr(CandidateRankingResponse(**payload), field) == score


@pytest.mark.parametrize("candidate_id", ["CAND-1", "CAND-0001", "cand-001", "001"])
def test_rejects_invalid_candidate_id(candidate_id: str) -> None:
    payload = _candidate_payload()
    payload["candidate_id"] = candidate_id

    with pytest.raises(ValidationError):
        CandidateRankingResponse(**payload)


def test_accepts_candidate_id_with_exactly_three_digits() -> None:
    payload = _candidate_payload()
    payload["candidate_id"] = "CAND-999"

    assert CandidateRankingResponse(**payload).candidate_id == "CAND-999"


@pytest.mark.parametrize("filename", ["", "  \t"])
def test_rejects_blank_filename(filename: str) -> None:
    payload = _candidate_payload()
    payload["filename"] = filename

    with pytest.raises(ValidationError):
        CandidateRankingResponse(**payload)


@pytest.mark.parametrize(
    "field",
    ["matched_skills", "missing_skills", "candidate_skills"],
)
def test_rejects_duplicate_normalized_candidate_skills(field: str) -> None:
    payload = _candidate_payload()
    payload[field] = ["Python", "  python  "]

    with pytest.raises(ValidationError, match="unique normalized"):
        CandidateRankingResponse(**payload)


def test_normalizes_skill_whitespace() -> None:
    payload = _candidate_payload()
    payload["matched_skills"] = ["  Natural   Language Processing  "]

    candidate = CandidateRankingResponse(**payload)

    assert candidate.matched_skills == ["Natural Language Processing"]


@pytest.mark.parametrize("field", ["job_skills", "extracted_skills"])
def test_rejects_duplicate_normalized_job_or_extracted_skills(field: str) -> None:
    payload: dict[str, object]
    if field == "job_skills":
        payload = _ranking_payload()
    else:
        payload = {
            "candidate_id": "CAND-001",
            "filename": "resume.pdf",
            "extracted_text": "Skills: Python",
            "extracted_skills": [],
        }
    payload[field] = ["SQL", " sql "]

    with pytest.raises(ValidationError, match="unique normalized"):
        if field == "job_skills":
            RankingResponse(**payload)
        else:
            ExtractedResumeResponse(**payload)


def test_rejects_blank_skill_names() -> None:
    payload = _candidate_payload()
    payload["candidate_skills"] = ["Python", "  "]

    with pytest.raises(ValidationError, match="must not be blank"):
        CandidateRankingResponse(**payload)


def test_human_review_cannot_be_disabled() -> None:
    candidate_payload = _candidate_payload()
    candidate_payload["review_required"] = False
    with pytest.raises(ValidationError, match="Human review is mandatory"):
        CandidateRankingResponse(**candidate_payload)

    ranking_payload = deepcopy(_ranking_payload())
    ranking_payload["human_review_required"] = False
    with pytest.raises(ValidationError, match="Human review is mandatory"):
        RankingResponse(**ranking_payload)


def test_protected_personal_attribute_fields_are_not_exposed() -> None:
    candidate_fields = set(CandidateRankingResponse.model_fields)
    assert not candidate_fields.intersection(
        {"name", "candidate_name", "age", "gender", "address", "religion", "race"}
    )
