"""In-process Streamlit services for resume ranking and result export."""

import csv
from dataclasses import dataclass
from io import StringIO
import math
from pathlib import Path, PurePath
from typing import Sequence

from app.parsers import (
    MAX_RESUME_SIZE_BYTES,
    SUPPORTED_EXTENSIONS,
    ResumeParsingError,
    extract_resume_text,
)
from app.preprocessing import (
    TextPreprocessingError,
    preprocess_text,
    sanitize_job_description,
    sanitize_resume_text,
)
from app.ranking import RankingError, rank_candidates
from app.schemas import (
    DEFAULT_METHODOLOGY,
    CandidateDocument,
    CandidateRankingResponse,
    RankingResponse,
)
from app.skills import SkillExtractionError, extract_skills

MAX_RESUMES_PER_REQUEST = 20
RANKING_CSV_FILENAME = "TalentMatch_AI_Candidate_Ranking.csv"
SAMPLE_JOB_DESCRIPTION_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "sample_job_description.txt"
)


class StreamlitServiceError(ValueError):
    """Raised when an upload or ranking request is invalid."""


@dataclass(frozen=True)
class ResumeUpload:
    """A resume filename and bytes held temporarily in memory."""

    filename: str
    content: bytes


@dataclass(frozen=True)
class UploadValidation:
    """Safe, user-facing metadata validation for one selected file."""

    is_valid: bool
    message: str


def load_sample_job_description() -> str:
    """Read the repository's sample job description without caching user data."""
    try:
        description = SAMPLE_JOB_DESCRIPTION_PATH.read_text(encoding="utf-8").strip()
    except OSError:
        raise StreamlitServiceError(
            "The sample job description could not be loaded."
        ) from None
    if not description:
        raise StreamlitServiceError("The sample job description is empty.")
    return description


def validate_upload_metadata(filename: str, size_bytes: int) -> UploadValidation:
    """Validate a selected filename and size without reading or parsing its content."""
    if not isinstance(filename, str) or not filename.strip():
        return UploadValidation(False, "A filename is required.")
    if isinstance(size_bytes, bool) or not isinstance(size_bytes, int) or size_bytes < 0:
        return UploadValidation(False, "The file size could not be validated.")
    if PurePath(filename).suffix.lower() not in SUPPORTED_EXTENSIONS:
        return UploadValidation(False, "Only PDF and DOCX resumes are accepted.")
    if size_bytes == 0:
        return UploadValidation(False, "This file is empty.")
    if size_bytes > MAX_RESUME_SIZE_BYTES:
        return UploadValidation(False, "Each resume must be no larger than 5 MB.")
    return UploadValidation(True, "Ready for analysis.")


def _validate_uploads(uploads: Sequence[ResumeUpload]) -> None:
    """Validate request count, file metadata, formats, and byte limits."""
    if not uploads:
        raise StreamlitServiceError("Upload at least one PDF or DOCX resume.")
    if len(uploads) > MAX_RESUMES_PER_REQUEST:
        raise StreamlitServiceError(
            f"Upload no more than {MAX_RESUMES_PER_REQUEST} resumes at a time."
        )
    for upload in uploads:
        if not isinstance(upload, ResumeUpload):
            raise StreamlitServiceError("Each upload must include a filename and file bytes.")
        if not isinstance(upload.content, bytes):
            raise StreamlitServiceError("Uploaded resume data must be bytes.")
        validation = validate_upload_metadata(upload.filename, len(upload.content))
        if not validation.is_valid:
            raise StreamlitServiceError(validation.message)


def rank_uploaded_resumes(
    job_description: str, uploads: Sequence[ResumeUpload]
) -> RankingResponse:
    """Parse and rank uploaded documents directly, without persistence or API calls."""
    if not isinstance(job_description, str) or not job_description.strip():
        raise StreamlitServiceError("Enter a nonblank job description.")
    _validate_uploads(uploads)

    clean_job = preprocess_text(sanitize_job_description(job_description))
    candidate_documents: list[CandidateDocument] = []
    filenames_by_id: dict[str, str] = {}
    try:
        for index, upload in enumerate(uploads, start=1):
            filename = PurePath(upload.filename).name
            extracted = extract_resume_text(filename, upload.content)
            clean_resume = preprocess_text(sanitize_resume_text(extracted))
            candidate_id = f"CAND-{index:03d}"
            filenames_by_id[candidate_id] = filename
            candidate_documents.append(
                CandidateDocument(candidate_id=candidate_id, text=clean_resume)
            )
        ranking_result = rank_candidates(clean_job, candidate_documents)
        job_skills = extract_skills(clean_job)
    except (
        ResumeParsingError,
        TextPreprocessingError,
        SkillExtractionError,
        RankingError,
    ) as error:
        raise StreamlitServiceError(str(error)) from None

    ranking = [
        CandidateRankingResponse(
            candidate_id=candidate.candidate_id,
            rank=candidate.rank,
            filename=filenames_by_id[candidate.candidate_id],
            final_score=candidate.final_score,
            text_similarity=candidate.text_similarity,
            skill_coverage=candidate.skill_coverage,
            matched_skills=candidate.matched_skills,
            missing_skills=candidate.missing_skills,
            candidate_skills=candidate.candidate_skills,
            review_required=True,
        )
        for candidate in ranking_result.candidates
    ]
    return RankingResponse(
        job_skills=job_skills,
        warnings=ranking_result.warnings,
        ranking=ranking,
        human_review_required=True,
        methodology=DEFAULT_METHODOLOGY,
    )


def ranking_to_csv(result: RankingResponse) -> str:
    """Serialize only ranking evidence and scores to spreadsheet-safe CSV."""
    fieldnames = (
        "rank",
        "candidate_id",
        "filename",
        "final_score",
        "text_similarity",
        "skill_coverage",
        "matched_skill_count",
        "matched_skills",
        "missing_skills",
        "candidate_skills",
        "review_required",
    )
    output = StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    for candidate in result.ranking:
        row = candidate.model_dump()
        row["matched_skills"] = "; ".join(candidate.matched_skills)
        row["missing_skills"] = "; ".join(candidate.missing_skills)
        row["candidate_skills"] = "; ".join(candidate.candidate_skills)
        row["matched_skill_count"] = len(candidate.matched_skills)
        for field in ("final_score", "text_similarity", "skill_coverage"):
            row[field] = f"{row[field]:.2f}"
        writer.writerow({field: _spreadsheet_safe(row[field]) for field in fieldnames})
    return output.getvalue()


def _spreadsheet_safe(value: object) -> object:
    """Neutralize spreadsheet formula prefixes in user-controlled text cells."""
    if isinstance(value, str) and value.startswith(("=", "+", "-", "@", "\t", "\r")):
        return f"'{value}"
    return value


def score_band(score: float) -> str:
    """Describe score strength for display without changing or interpreting ranking."""
    if (
        isinstance(score, bool)
        or not isinstance(score, (int, float))
        or not math.isfinite(score)
        or not 0 <= score <= 100
    ):
        raise ValueError("Evidence scores must be finite values between 0 and 100.")
    if score >= 70:
        return "Strong evidence"
    if score >= 40:
        return "Moderate evidence"
    return "Limited evidence"


def validate_comparison_ids(
    first_id: str, second_id: str, available_ids: Sequence[str]
) -> tuple[str, str]:
    """Require a comparison pair to contain two distinct available candidate IDs."""
    available = set(available_ids)
    if first_id not in available or second_id not in available:
        raise StreamlitServiceError("Select candidate IDs from the current ranking.")
    if first_id == second_id:
        raise StreamlitServiceError("Select two different candidate IDs to compare.")
    return first_id, second_id
