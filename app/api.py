"""FastAPI endpoints for explainable resume extraction and ranking."""

from pathlib import PurePath
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.parsers import (
    MAX_RESUME_SIZE_BYTES,
    SUPPORTED_EXTENSIONS,
    ResumeParseError,
    ResumeTooLargeError,
    UnsupportedResumeTypeError,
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
    HUMAN_REVIEW_NOTICE,
    CandidateDocument,
    CandidateRankingResponse,
    ErrorResponse,
    ExtractedResumeResponse,
    HealthResponse,
    RankingResponse,
)
from app.skills import SkillExtractionError, extract_skills

MAX_RESUMES_PER_REQUEST = 20


class ExtractResumeAPIResponse(ExtractedResumeResponse):
    """Extraction response with the required extracted-character count."""

    character_count: int = Field(
        ge=1,
        description="Number of characters in the normalized extracted resume text.",
        examples=[1240],
    )


app = FastAPI(
    title="TalentMatch AI API",
    summary="Explainable resume extraction and candidate ranking",
    description=(
        "Provides decision support only. Ranking results require qualified "
        "human review and must not be used to make automatic hiring decisions."
    ),
    version="0.1.0",
)


def _error_payload(error: str, message: str, status_code: int) -> JSONResponse:
    """Create a safe structured error response without internal details."""
    payload = ErrorResponse(error=error, message=message)
    return JSONResponse(status_code=status_code, content=payload.model_dump())


@app.exception_handler(UnsupportedResumeTypeError)
async def unsupported_resume_handler(
    request: Request, error: UnsupportedResumeTypeError
) -> JSONResponse:
    """Return a safe unsupported-media response."""
    return _error_payload("unsupported_file_type", str(error), 415)


@app.exception_handler(ResumeTooLargeError)
async def oversized_resume_handler(
    request: Request, error: ResumeTooLargeError
) -> JSONResponse:
    """Return a safe payload-too-large response."""
    return _error_payload("file_too_large", str(error), 413)


@app.exception_handler(ResumeParseError)
async def resume_parse_handler(request: Request, error: ResumeParseError) -> JSONResponse:
    """Return a concise error for empty or corrupted resume files."""
    return _error_payload("invalid_resume", str(error), 400)


@app.exception_handler(TextPreprocessingError)
async def text_preprocessing_handler(
    request: Request, error: TextPreprocessingError
) -> JSONResponse:
    """Return a concise error for unusable text."""
    return _error_payload("invalid_text", str(error), 400)


@app.exception_handler(SkillExtractionError)
async def skill_extraction_handler(
    request: Request, error: SkillExtractionError
) -> JSONResponse:
    """Return a safe error if skill extraction fails."""
    return _error_payload("skill_extraction_failed", str(error), 400)


@app.exception_handler(RankingError)
async def ranking_error_handler(request: Request, error: RankingError) -> JSONResponse:
    """Return a safe error if ranking inputs are invalid."""
    return _error_payload("ranking_failed", str(error), 400)


@app.exception_handler(RequestValidationError)
async def request_validation_handler(
    request: Request, error: RequestValidationError
) -> JSONResponse:
    """Avoid echoing submitted form or upload data in validation responses."""
    missing_fields = sorted(
        {
            str(item["loc"][-1])
            for item in error.errors()
            if item.get("type") == "missing" and item.get("loc")
        }
    )
    message = (
        f"Missing required request field(s): {', '.join(missing_fields)}."
        if missing_fields
        else "Request fields are invalid."
    )
    return _error_payload(
        "invalid_request",
        message,
        422,
    )


@app.exception_handler(HTTPException)
async def http_error_handler(request: Request, error: HTTPException) -> JSONResponse:
    """Return consistent safe error bodies for expected request failures."""
    error_code = {
        400: "bad_request",
        413: "file_too_large",
        415: "unsupported_file_type",
        422: "invalid_request",
    }.get(error.status_code, "request_failed")
    return _error_payload(error_code, str(error.detail), error.status_code)


@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Check API health",
    description="Return service status without loading NLP or ranking resources.",
)
def health_check() -> HealthResponse:
    """Return a lightweight service health status."""
    return HealthResponse(status="ok")


async def _parse_upload(upload: UploadFile) -> tuple[str, str]:
    """Validate, read, parse, and sanitize one upload without saving it."""
    supplied_filename = upload.filename or ""
    suffix = PurePath(supplied_filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise UnsupportedResumeTypeError("Only PDF and DOCX resumes are accepted.")

    filename = PurePath(supplied_filename).name
    content = await upload.read(MAX_RESUME_SIZE_BYTES + 1)
    if len(content) > MAX_RESUME_SIZE_BYTES:
        raise ResumeTooLargeError("Resume files must be no larger than 5 MB.")

    extracted_text = extract_resume_text(filename, content)
    resume_text = preprocess_text(sanitize_resume_text(extracted_text))
    return filename, resume_text


@app.post(
    "/extract",
    response_model=ExtractResumeAPIResponse,
    summary="Extract resume text and skills",
    description=(
        "Accept one PDF or DOCX resume up to 5 MB. Files are parsed in memory "
        "and are not permanently stored."
    ),
)
async def extract_resume(
    resume: Annotated[UploadFile, File(description="PDF or DOCX resume, up to 5 MB.")],
) -> ExtractResumeAPIResponse:
    """Extract normalized resume text and explicitly matched skills."""
    filename, extracted_text = await _parse_upload(resume)
    return ExtractResumeAPIResponse(
        candidate_id="CAND-001",
        filename=filename,
        extracted_text=extracted_text,
        character_count=len(extracted_text),
        extracted_skills=extract_skills(extracted_text),
    )


@app.post(
    "/rank",
    response_model=RankingResponse,
    summary="Rank uploaded resumes",
    description=(
        "Rank up to 20 PDF or DOCX resumes against a job description. Candidate "
        "filenames are retained only for result identification, never scoring. "
        "All results require human review."
    ),
)
async def rank_resumes(
    job_description: Annotated[
        str, Form(description="Job-related criteria used for explainable matching.")
    ],
    resumes: Annotated[
        list[UploadFile], File(description="Between 1 and 20 PDF or DOCX resumes.")
    ],
) -> RankingResponse:
    """Parse and rank a bounded set of resumes with human-review safeguards."""
    if not job_description.strip():
        raise HTTPException(
            status_code=422,
            detail="The job_description form field must not be blank.",
        )
    if not resumes:
        raise HTTPException(
            status_code=422,
            detail="Upload at least one resume.",
        )
    if len(resumes) > MAX_RESUMES_PER_REQUEST:
        raise HTTPException(
            status_code=422,
            detail=f"No more than {MAX_RESUMES_PER_REQUEST} resumes may be ranked at once.",
        )

    clean_job_description = preprocess_text(
        sanitize_job_description(job_description)
    )
    candidate_documents: list[CandidateDocument] = []
    filenames_by_id: dict[str, str] = {}
    for index, resume in enumerate(resumes, start=1):
        filename, resume_text = await _parse_upload(resume)
        candidate_id = f"CAND-{index:03d}"
        filenames_by_id[candidate_id] = filename
        candidate_documents.append(
            CandidateDocument(candidate_id=candidate_id, text=resume_text)
        )

    result = rank_candidates(clean_job_description, candidate_documents)
    return RankingResponse(
        job_skills=extract_skills(clean_job_description),
        warnings=result.warnings,
        ranking=[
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
            for candidate in result.candidates
        ],
        human_review_required=True,
        methodology=DEFAULT_METHODOLOGY,
    )


@app.get(
    "/",
    summary="Get API metadata",
    description="Return basic API metadata and responsible-use guidance.",
)
def api_metadata() -> dict[str, str]:
    """Return service metadata and the responsible-use notice."""
    return {
        "name": app.title,
        "version": app.version,
        "notice": HUMAN_REVIEW_NOTICE,
    }
