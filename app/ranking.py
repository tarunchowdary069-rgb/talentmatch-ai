"""Deterministic, explainable candidate ranking."""

from dataclasses import dataclass
from typing import TypeAlias

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.preprocessing import sanitize_job_description, sanitize_resume_text
from app.schemas import CandidateDocument, HUMAN_REVIEW_NOTICE
from app.skills import extract_skills

TEXT_WEIGHT = 0.70
SKILL_WEIGHT = 0.30
CandidateInput: TypeAlias = CandidateDocument | str


class RankingError(ValueError):
    """Raised when candidate inputs cannot be ranked."""


@dataclass(frozen=True)
class CandidateRankingResult:
    """Ranking details and matching evidence for one generated candidate ID."""

    candidate_id: str
    rank: int
    final_score: float
    text_similarity: float
    skill_coverage: float
    matched_skills: list[str]
    missing_skills: list[str]
    candidate_skills: list[str]
    review_required: bool = True

    @property
    def score(self) -> float:
        """Compatibility alias used by the current API response schema."""
        return self.final_score

    @property
    def tfidf_similarity(self) -> float:
        """Return cosine similarity in the unit interval for the API schema."""
        return self.text_similarity / 100

    @property
    def required_skill_coverage(self) -> float:
        """Return skill coverage in the unit interval for the API schema."""
        return self.skill_coverage / 100

    @property
    def matched_required_skills(self) -> list[str]:
        """Compatibility alias used by the current API response schema."""
        return self.matched_skills

    @property
    def missing_required_skills(self) -> list[str]:
        """Compatibility alias used by the current API response schema."""
        return self.missing_skills

    @property
    def requires_human_review(self) -> bool:
        """Compatibility alias used by the current API response schema."""
        return self.review_required


@dataclass(frozen=True)
class RankingResult:
    """Ranked results, warnings, and the mandatory human-review notice."""

    candidates: list[CandidateRankingResult]
    warnings: list[str]
    notice: str = HUMAN_REVIEW_NOTICE


@dataclass(frozen=True)
class _ScoredCandidate:
    """Unranked candidate details retained for stable sorting."""

    raw_score: float
    upload_index: int
    candidate_id: str
    final_score: float
    text_similarity: float
    skill_coverage: float
    matched_skills: list[str]
    missing_skills: list[str]
    candidate_skills: list[str]


def _candidate_text(candidate: CandidateInput) -> str:
    """Read only resume text; IDs and upload filenames never enter scoring."""
    if isinstance(candidate, CandidateDocument):
        return candidate.text
    if isinstance(candidate, str):
        return candidate
    raise RankingError("Each candidate must provide resume text.")


def _clamp_score(value: float) -> float:
    """Clamp a score component to the required 0–100 range."""
    return min(100.0, max(0.0, value))


def rank_candidates(
    job_description: str, candidates: list[CandidateInput]
) -> RankingResult:
    """Rank resumes by weighted TF-IDF similarity and required-skill coverage.

    Candidate IDs are generated from stable input order. Candidate names and
    filenames are not read by this function or passed to either scoring step.
    """
    if not isinstance(job_description, str) or not job_description.strip():
        raise RankingError("The job description must not be blank.")
    if not candidates:
        raise RankingError("At least one candidate resume is required.")

    clean_job = sanitize_job_description(job_description)
    if not clean_job:
        raise RankingError("The job description has no usable text.")

    candidate_texts = [_candidate_text(candidate) for candidate in candidates]
    clean_resumes = [sanitize_resume_text(text) for text in candidate_texts]
    if any(not resume for resume in clean_resumes):
        raise RankingError("Each candidate resume must contain usable text.")

    required_skills = extract_skills(clean_job)
    candidate_skills = [extract_skills(resume) for resume in clean_resumes]
    warnings: list[str] = []
    if required_skills:
        required_skill_set = set(required_skills)
    else:
        required_skill_set = set()
        warnings.append(
            "No required skills were detected in the job description; "
            "skill coverage is set to 0 for every candidate."
        )

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        stop_words="english",
        min_df=1,
        sublinear_tf=True,
    )
    try:
        tfidf_matrix = vectorizer.fit_transform([clean_job, *clean_resumes])
    except ValueError as error:
        raise RankingError(
            "The job description and resumes must contain usable text for TF-IDF."
        ) from error
    similarities = cosine_similarity(
        tfidf_matrix[0:1], tfidf_matrix[1:]
    ).flatten()

    ranked_inputs: list[_ScoredCandidate] = []
    for index, (candidate_skills_for_resume, similarity) in enumerate(
        zip(candidate_skills, similarities, strict=True)
    ):
        candidate_skill_set = set(candidate_skills_for_resume)
        matched = sorted(
            required_skill_set.intersection(candidate_skill_set), key=str.casefold
        )
        missing = sorted(
            required_skill_set.difference(candidate_skill_set), key=str.casefold
        )
        coverage = (
            100 * len(matched) / len(required_skill_set)
            if required_skill_set
            else 0.0
        )
        text_score = _clamp_score(float(similarity) * 100)
        skill_score = _clamp_score(coverage)
        final_score = _clamp_score(
            TEXT_WEIGHT * text_score + SKILL_WEIGHT * skill_score
        )
        candidate_id = f"CAND-{index + 1:03d}"
        ranked_inputs.append(
            _ScoredCandidate(
                raw_score=final_score,
                upload_index=index,
                candidate_id=candidate_id,
                final_score=round(final_score, 2),
                text_similarity=text_score,
                skill_coverage=skill_score,
                matched_skills=matched,
                missing_skills=missing,
                candidate_skills=candidate_skills_for_resume,
            )
        )

    ranked_inputs.sort(key=lambda item: (-item.raw_score, item.upload_index))
    ranked_candidates = [
        CandidateRankingResult(
            candidate_id=scored.candidate_id,
            rank=rank,
            final_score=scored.final_score,
            text_similarity=scored.text_similarity,
            skill_coverage=scored.skill_coverage,
            matched_skills=scored.matched_skills,
            missing_skills=scored.missing_skills,
            candidate_skills=scored.candidate_skills,
            review_required=True,
        )
        for rank, scored in enumerate(ranked_inputs, start=1)
    ]
    return RankingResult(candidates=ranked_candidates, warnings=warnings)
