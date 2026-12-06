"""Deterministic, explainable candidate ranking."""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.preprocessing import sanitize_job_description, sanitize_resume_text
from app.schemas import CandidateDocument, RankedCandidate, RankingResponse
from app.skills import extract_skills

TEXT_WEIGHT = 0.70
SKILL_WEIGHT = 0.30


class RankingError(ValueError):
    """Raised when candidate inputs cannot be ranked."""


def rank_candidates(
    job_description: str, candidates: list[CandidateDocument]
) -> RankingResponse:
    """Rank generated candidate IDs using text similarity and required skills."""
    if not candidates:
        raise RankingError("At least one candidate resume is required.")
    candidate_ids = [candidate.candidate_id for candidate in candidates]
    if len(candidate_ids) != len(set(candidate_ids)):
        raise RankingError("Candidate IDs must be unique.")

    clean_job = sanitize_job_description(job_description)
    clean_resumes = [sanitize_resume_text(candidate.text) for candidate in candidates]
    if not clean_job or any(not resume for resume in clean_resumes):
        raise RankingError("Job description and resumes must contain usable text.")

    required_skills = extract_skills(clean_job)
    candidate_skills = [extract_skills(resume) for resume in clean_resumes]
    try:
        matrix = TfidfVectorizer().fit_transform(
            [
                " ".join(required_skills),
                *(" ".join(skills) for skills in candidate_skills),
            ]
        )
    except ValueError as error:
        raise RankingError(
            "The job description and resumes must contain recognized taxonomy skills."
        ) from error
    similarities = cosine_similarity(matrix[0:1], matrix[1:]).flatten()

    ranked: list[RankedCandidate] = []
    for candidate, skills, similarity in zip(
        candidates, candidate_skills, similarities, strict=True
    ):
        candidate_skill_set = set(skills)
        matched_skills = sorted(
            candidate_skill_set.intersection(required_skills), key=str.casefold
        )
        missing_skills = sorted(
            set(required_skills).difference(candidate_skill_set), key=str.casefold
        )
        coverage = len(matched_skills) / len(required_skills) if required_skills else 0.0
        score = 100 * (TEXT_WEIGHT * float(similarity) + SKILL_WEIGHT * coverage)
        ranked.append(
            RankedCandidate(
                candidate_id=candidate.candidate_id,
                score=round(score, 2),
                tfidf_similarity=round(float(similarity), 4),
                required_skill_coverage=round(coverage, 4),
                matched_required_skills=matched_skills,
                missing_required_skills=missing_skills,
            )
        )
    ranked.sort(key=lambda result: (-result.score, result.candidate_id))
    return RankingResponse(candidates=ranked)
