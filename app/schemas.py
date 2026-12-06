"""Validated API schemas for TalentMatch AI."""

import unicodedata
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, field_validator

HUMAN_REVIEW_NOTICE = (
    "Decision support only: every result requires qualified human review. "
    "This system must not make automatic hiring decisions."
)
DEFAULT_METHODOLOGY = (
    "Final score = 70% TF-IDF cosine similarity + 30% required-skill coverage; "
    "scores are normalized to 0-100 and require human review."
)

CandidateId = Annotated[
    str,
    Field(
        pattern=r"^CAND-\d{3}$",
        description="Generated anonymous candidate identifier.",
        examples=["CAND-001"],
    ),
]
Score = Annotated[
    float,
    Field(
        ge=0,
        le=100,
        description="A normalized score between 0 and 100.",
        examples=[82.5],
    ),
]


class APIModel(BaseModel):
    """Base schema configuration shared by API request and response models."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


def _normalize_unique_skills(skills: list[str]) -> list[str]:
    """Normalize whitespace and reject empty or duplicate skill labels."""
    normalized: list[str] = []
    seen: set[str] = set()
    for skill in skills:
        value = " ".join(unicodedata.normalize("NFKC", skill).split())
        if not value:
            raise ValueError("Skill names must not be blank.")
        key = value.casefold()
        if key in seen:
            raise ValueError("Skill lists must contain unique normalized strings.")
        seen.add(key)
        normalized.append(value)
    return normalized


def _validate_filename(filename: str) -> str:
    """Reject blank filenames and return a trimmed value."""
    if not filename.strip():
        raise ValueError("Filename must not be blank.")
    return filename.strip()


class CandidateDocument(APIModel):
    """Anonymized resume text passed to ranking logic."""

    candidate_id: str = Field(
        min_length=1,
        description="Opaque identifier supplied for internal candidate tracking.",
        examples=["upload-001"],
    )
    text: str = Field(
        min_length=1,
        description="Extracted resume text after sensitive-header filtering.",
        examples=["Skills\nPython and SQL"],
    )


class HealthResponse(APIModel):
    """Simple service health status."""

    status: str = Field(
        min_length=1,
        description="Short health state returned by the API.",
        examples=["ok"],
    )
    message: str | None = Field(
        default=None,
        description="Optional operational status summary.",
        examples=["TalentMatch API is ready."],
    )


class ExtractedResumeResponse(APIModel):
    """Text extraction result associated with a generated candidate ID."""

    candidate_id: CandidateId
    filename: str = Field(
        description="Uploaded document filename; do not include a person's name.",
        examples=["resume-001.pdf"],
    )
    extracted_text: str = Field(
        min_length=1,
        description="Normalized text extracted from the uploaded PDF or DOCX.",
        examples=["Skills\nPython and SQL"],
    )
    extracted_skills: list[str] = Field(
        default_factory=list,
        description="Canonical taxonomy skills explicitly found in the document.",
        examples=[["Python", "SQL"]],
    )

    @field_validator("filename")
    @classmethod
    def filename_must_not_be_blank(cls, filename: str) -> str:
        """Reject whitespace-only upload filenames."""
        return _validate_filename(filename)

    @field_validator("extracted_skills")
    @classmethod
    def normalize_unique_extracted_skills(cls, skills: list[str]) -> list[str]:
        """Normalize extracted skill labels and reject duplicate values."""
        return _normalize_unique_skills(skills)


class CandidateRankingResponse(APIModel):
    """Explainable ranking result for one anonymized candidate."""

    candidate_id: CandidateId
    rank: int = Field(
        ge=1,
        description="One-based rank in the returned candidate list.",
        examples=[1],
    )
    filename: str = Field(
        description="Uploaded document filename; do not include a person's name.",
        examples=["resume-001.pdf"],
    )
    final_score: Score
    text_similarity: Score
    skill_coverage: Score
    matched_skills: list[str] = Field(
        description="Required skills found in the candidate resume.",
        examples=[["Python", "SQL"]],
    )
    missing_skills: list[str] = Field(
        description="Required skills not found in the candidate resume.",
        examples=[["Machine Learning"]],
    )
    candidate_skills: list[str] = Field(
        description="Canonical skills explicitly found in the candidate resume.",
        examples=[["Machine Learning", "Python", "SQL"]],
    )
    review_required: bool = Field(
        description="Always true; a qualified person must review this result.",
        examples=[True],
    )

    @field_validator(
        "matched_skills",
        "missing_skills",
        "candidate_skills",
        mode="after",
    )
    @classmethod
    def normalize_unique_skills(cls, skills: list[str]) -> list[str]:
        """Normalize whitespace and reject empty or duplicate skill labels."""
        return _normalize_unique_skills(skills)

    @field_validator("filename")
    @classmethod
    def filename_must_not_be_blank(cls, filename: str) -> str:
        """Reject whitespace-only upload filenames."""
        return _validate_filename(filename)

    @field_validator("review_required")
    @classmethod
    def require_human_review(cls, required: bool) -> bool:
        """Prevent response records from disabling required human review."""
        if not required:
            raise ValueError("Human review is mandatory.")
        return required


class RankingResponse(APIModel):
    """Ordered candidate results with methodology and review safeguards."""

    job_skills: list[str] = Field(
        description="Canonical required skills detected in the job description.",
        examples=[["Python", "SQL"]],
    )
    warnings: list[str] = Field(
        description="Caveats relevant to interpreting the ranking.",
        examples=[["No required skills were detected in the job description."]],
    )
    ranking: list[CandidateRankingResponse] = Field(
        description="Candidates ordered by final score, with explainable evidence.",
        examples=[[]],
    )
    human_review_required: bool = Field(
        default=True,
        description="Always true; the system must not make automatic hiring decisions.",
        examples=[True],
    )
    methodology: str = Field(
        min_length=1,
        description="Description of the ranking components and score calculation.",
        examples=[DEFAULT_METHODOLOGY],
    )

    @field_validator("job_skills")
    @classmethod
    def normalize_unique_job_skills(cls, skills: list[str]) -> list[str]:
        """Normalize whitespace and reject empty or duplicate job skills."""
        return _normalize_unique_skills(skills)

    @field_validator("human_review_required")
    @classmethod
    def human_review_cannot_be_disabled(cls, required: bool) -> bool:
        """Keep human review mandatory in every ranking response."""
        if not required:
            raise ValueError("Human review is mandatory.")
        return required


class ErrorResponse(APIModel):
    """Safe public error payload without internal exception details."""

    error: str = Field(
        min_length=1,
        description="Short, safe error category.",
        examples=["invalid_resume"],
    )
    message: str = Field(
        min_length=1,
        description="User-facing explanation that does not expose stack traces.",
        examples=["The uploaded document could not be parsed."],
    )
