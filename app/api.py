"""FastAPI endpoints for explainable resume ranking."""

from uuid import uuid4

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from app.parsers import (
    ResumeParseError,
    ResumeTooLargeError,
    UnsupportedResumeTypeError,
    extract_resume_text,
)
from app.preprocessing import sanitize_job_description, sanitize_resume_text
from app.ranking import RankingError, rank_candidates
from app.schemas import CandidateDocument, RankingResponse
from app.skills import SkillExtractionError

app = FastAPI(
    title="TalentMatch AI",
    description=(
        "Explainable candidate-ranking decision support. "
        "Results require human review and must not determine hiring decisions."
    ),
    version="0.1.0",
)


@app.get("/health")
def health_check() -> dict[str, str]:
    """Return basic service health."""
    return {"status": "ok"}


@app.post("/rank", response_model=RankingResponse)
async def rank_resumes(
    job_description: str = Form(..., min_length=1),
    resumes: list[UploadFile] = File(...),
) -> RankingResponse:
    """Extract, anonymize, and rank uploaded PDF and DOCX resumes."""
    candidate_documents: list[CandidateDocument] = []
    try:
        clean_job_description = sanitize_job_description(job_description)
        if not clean_job_description:
            raise HTTPException(
                status_code=400,
                detail="The job description has no usable text after filtering.",
            )
        for resume in resumes:
            content = await resume.read()
            raw_text = extract_resume_text(resume.filename or "", content)
            clean_text = sanitize_resume_text(raw_text)
            if not clean_text:
                raise HTTPException(
                    status_code=400,
                    detail="A resume has no usable text after filtering.",
                )
            candidate_documents.append(
                CandidateDocument(candidate_id=str(uuid4()), text=clean_text)
            )
        return rank_candidates(clean_job_description, candidate_documents)
    except ResumeTooLargeError as error:
        raise HTTPException(status_code=413, detail=str(error)) from error
    except (
        UnsupportedResumeTypeError,
        ResumeParseError,
        SkillExtractionError,
        RankingError,
    ) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
