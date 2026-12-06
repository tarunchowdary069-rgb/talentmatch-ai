"""FastAPI tests using in-memory resume documents."""

from io import BytesIO

import pymupdf
import pytest
from docx import Document
from fastapi.testclient import TestClient

from app.api import app
from app.parsers import MAX_RESUME_SIZE_BYTES

client = TestClient(app)
DOCX_CONTENT_TYPE = (
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
)


def _make_docx(*paragraphs: str) -> bytes:
    """Create a DOCX entirely in memory for endpoint tests."""
    document = Document()
    for paragraph in paragraphs:
        document.add_paragraph(paragraph)
    buffer = BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def _make_pdf(text: str = "Skills\nPython and SQL") -> bytes:
    """Create a PDF entirely in memory for endpoint tests."""
    with pymupdf.open() as document:
        page = document.new_page()
        for index, line in enumerate(text.splitlines()):
            page.insert_text((72, 72 + 18 * index), line)
        return document.tobytes()


def test_health_endpoint_returns_service_status_without_nlp_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_skill_load(_: str) -> list[str]:
        raise AssertionError("Health checks must not load skill extraction.")

    monkeypatch.setattr("app.api.extract_skills", unexpected_skill_load)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_extract_endpoint_returns_generated_id_count_and_skills() -> None:
    content = _make_docx("Candidate Private", "Skills", "Python and SQL")

    response = client.post(
        "/extract",
        files={"resume": ("candidate.docx", content, DOCX_CONTENT_TYPE)},
    )

    assert response.status_code == 200
    result = response.json()
    assert result["candidate_id"] == "CAND-001"
    assert result["filename"] == "candidate.docx"
    assert result["character_count"] == len(result["extracted_text"])
    assert result["extracted_skills"] == ["Python", "SQL"]
    assert "Candidate Private" not in result["extracted_text"]


def test_extract_endpoint_accepts_valid_pdf() -> None:
    response = client.post(
        "/extract",
        files={"resume": ("resume.PDF", _make_pdf(), "application/pdf")},
    )

    assert response.status_code == 200
    assert response.json()["filename"] == "resume.PDF"
    assert "Python" in response.json()["extracted_skills"]


def test_rank_endpoint_returns_explainable_response_schema() -> None:
    files = [
        ("resumes", ("alice_resume.docx", _make_docx("Skills", "Python SQL"), DOCX_CONTENT_TYPE)),
        (
            "resumes",
            ("bob_resume.docx", _make_docx("Skills", "Python and communication"), DOCX_CONTENT_TYPE),
        ),
    ]

    response = client.post(
        "/rank",
        data={"job_description": "Required skills: Python, SQL"},
        files=files,
    )

    assert response.status_code == 200
    result = response.json()
    assert result["human_review_required"] is True
    assert result["job_skills"] == ["Python", "SQL"]
    assert result["methodology"]
    assert len(result["ranking"]) == 2
    first = result["ranking"][0]
    assert set(first) == {
        "candidate_id",
        "rank",
        "filename",
        "final_score",
        "text_similarity",
        "skill_coverage",
        "matched_skills",
        "missing_skills",
        "candidate_skills",
        "review_required",
    }
    assert first["candidate_id"].startswith("CAND-")
    assert first["review_required"] is True
    assert first["filename"] in {"alice_resume.docx", "bob_resume.docx"}
    assert 0 <= first["final_score"] <= 100


def test_rank_endpoint_rejects_unsupported_extension_with_415() -> None:
    response = client.post(
        "/rank",
        data={"job_description": "Python engineer"},
        files={"resumes": ("resume.txt", b"Python experience", "text/plain")},
    )

    assert response.status_code == 415
    assert response.json()["error"] == "unsupported_file_type"
    assert "Only PDF and DOCX" in response.json()["message"]


def test_extract_endpoint_rejects_oversized_upload_with_413() -> None:
    response = client.post(
        "/extract",
        files={
            "resume": (
                "oversized.pdf",
                b"x" * (MAX_RESUME_SIZE_BYTES + 1),
                "application/pdf",
            )
        },
    )

    assert response.status_code == 413
    assert response.json()["error"] == "file_too_large"


def test_rank_endpoint_rejects_blank_job_description_with_422() -> None:
    response = client.post(
        "/rank",
        data={"job_description": "   "},
        files={
            "resumes": (
                "resume.docx",
                _make_docx("Skills", "Python"),
                DOCX_CONTENT_TYPE,
            )
        },
    )

    assert response.status_code == 422
    assert "must not be blank" in response.json()["message"]


def test_rank_endpoint_requires_at_least_one_resume() -> None:
    response = client.post("/rank", data={"job_description": "Python"})

    assert response.status_code == 422
    assert "resumes" in response.json()["message"]


def test_rank_endpoint_rejects_more_than_twenty_resumes() -> None:
    content = _make_docx("Skills", "Python")
    files = [
        ("resumes", (f"resume-{index}.docx", content, DOCX_CONTENT_TYPE))
        for index in range(21)
    ]

    response = client.post(
        "/rank",
        data={"job_description": "Python"},
        files=files,
    )

    assert response.status_code == 422
    assert "No more than 20 resumes" in response.json()["message"]


@pytest.mark.parametrize(
    ("filename", "content", "media_type"),
    [
        ("broken.pdf", b"not a PDF", "application/pdf"),
        ("broken.docx", b"not a DOCX", DOCX_CONTENT_TYPE),
    ],
)
def test_corrupted_resume_is_rejected_without_internal_details(
    filename: str, content: bytes, media_type: str
) -> None:
    response = client.post(
        "/extract",
        files={"resume": (filename, content, media_type)},
    )

    assert response.status_code == 400
    assert response.json()["error"] == "invalid_resume"
    assert "corrupted" in response.json()["message"]
    assert "Traceback" not in response.text


def test_empty_uploads_are_rejected_safely() -> None:
    response = client.post(
        "/rank",
        data={"job_description": "Python"},
        files=[
            ("resumes", ("empty-a.docx", b"", DOCX_CONTENT_TYPE)),
            ("resumes", ("empty-b.docx", b"", DOCX_CONTENT_TYPE)),
        ],
    )

    assert response.status_code == 400
    assert response.json()["error"] == "invalid_resume"
    assert "empty" in response.json()["message"]


def test_root_returns_api_metadata_and_responsible_use_notice() -> None:
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["name"] == "TalentMatch AI API"
    assert "human review" in response.json()["notice"]
    assert "automatic hiring decisions" in response.json()["notice"]
