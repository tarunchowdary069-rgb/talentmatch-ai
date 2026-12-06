"""Tests for the public API and its mandatory review notice."""

from fastapi.testclient import TestClient

from app.api import app

client = TestClient(app)


def test_health_endpoint() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_rank_endpoint_rejects_unsupported_resume_format() -> None:
    response = client.post(
        "/rank",
        data={"job_description": "Python engineer"},
        files={"resumes": ("resume.txt", b"Python experience", "text/plain")},
    )

    assert response.status_code == 400
    assert "Only PDF and DOCX" in response.json()["detail"]


def test_rank_endpoint_returns_generated_id_and_human_review_notice() -> None:
    from io import BytesIO

    from docx import Document

    document = Document()
    document.add_paragraph("Experience")
    document.add_paragraph("Python machine learning with SQL")
    buffer = BytesIO()
    document.save(buffer)
    response = client.post(
        "/rank",
        data={"job_description": "Python machine learning with SQL"},
        files={
            "resumes": (
                "resume.docx",
                buffer.getvalue(),
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )

    assert response.status_code == 200
    result = response.json()
    assert "must not make automatic hiring decisions" in result["notice"]
    assert result["candidates"][0]["candidate_id"]
    assert result["candidates"][0]["requires_human_review"] is True
