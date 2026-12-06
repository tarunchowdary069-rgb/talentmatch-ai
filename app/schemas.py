"""Validated request and response schemas for candidate ranking."""

from pydantic import BaseModel, Field

HUMAN_REVIEW_NOTICE = (
    "Decision support only: every result requires qualified human review. "
    "This system must not make automatic hiring decisions."
)


class CandidateDocument(BaseModel):
    """An anonymized resume document identified only by a generated ID."""

    candidate_id: str = Field(min_length=1)
    text: str = Field(min_length=1)


class RankedCandidate(BaseModel):
    """A scored candidate with interpretable matching evidence."""

    candidate_id: str
    score: float = Field(ge=0, le=100)
    tfidf_similarity: float = Field(ge=0, le=1)
    required_skill_coverage: float = Field(ge=0, le=1)
    matched_required_skills: list[str]
    missing_required_skills: list[str]
    requires_human_review: bool = True


class RankingResponse(BaseModel):
    """Ranking results and the mandatory human-review notice."""

    candidates: list[RankedCandidate]
    notice: str = HUMAN_REVIEW_NOTICE
