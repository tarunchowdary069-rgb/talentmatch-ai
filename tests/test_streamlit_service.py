"""Tests for the Streamlit app's in-process ranking services."""

import csv
from io import BytesIO, StringIO

import pytest
from docx import Document

from app.parsers import MAX_RESUME_SIZE_BYTES
from app.streamlit_service import (
    MAX_RESUMES_PER_REQUEST,
    RANKING_CSV_FILENAME,
    ResumeUpload,
    StreamlitServiceError,
    rank_uploaded_resumes,
    ranking_to_csv,
    score_band,
    validate_comparison_ids,
    validate_upload_metadata,
)


def _make_docx(*paragraphs: str) -> bytes:
    """Create a DOCX entirely in memory for service tests."""
    document = Document()
    for paragraph in paragraphs:
        document.add_paragraph(paragraph)
    buffer = BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def _upload(filename: str, *paragraphs: str) -> ResumeUpload:
    """Build one in-memory DOCX upload."""
    return ResumeUpload(filename=filename, content=_make_docx(*paragraphs))


def test_ranks_valid_uploads_directly_with_explainable_scores() -> None:
    result = rank_uploaded_resumes(
        "Required skills: Python, SQL, and machine learning",
        [
            _upload("bi-resume.docx", "Skills", "Python SQL machine learning"),
            _upload("data-resume.docx", "Skills", "Python SQL"),
        ],
    )

    assert result.job_skills == ["Machine Learning", "Python", "SQL"]
    assert len(result.ranking) == 2
    assert result.ranking[0].candidate_id == "CAND-001"
    assert result.ranking[0].filename == "bi-resume.docx"
    assert result.ranking[0].matched_skills
    assert result.human_review_required is True
    assert all(candidate.review_required for candidate in result.ranking)


def test_rejects_more_than_twenty_resumes() -> None:
    uploads = [
        _upload(f"resume-{index}.docx", "Skills", "Python")
        for index in range(MAX_RESUMES_PER_REQUEST + 1)
    ]

    with pytest.raises(StreamlitServiceError, match="no more than 20"):
        rank_uploaded_resumes("Python developer", uploads)


def test_rejects_resume_over_five_megabytes() -> None:
    upload = ResumeUpload(
        filename="oversized.pdf",
        content=b"x" * (MAX_RESUME_SIZE_BYTES + 1),
    )

    with pytest.raises(StreamlitServiceError, match="no larger than 5 MB"):
        rank_uploaded_resumes("Python developer", [upload])


def test_rejects_unsupported_file_extension() -> None:
    upload = ResumeUpload(filename="resume.txt", content=b"resume")

    with pytest.raises(StreamlitServiceError, match="Only PDF and DOCX"):
        rank_uploaded_resumes("Python developer", [upload])


@pytest.mark.parametrize(
    ("filename", "content"),
    [
        ("corrupt.pdf", b"not a PDF"),
        ("corrupt.docx", b"not a DOCX"),
    ],
)
def test_rejects_corrupted_resumes_safely(filename: str, content: bytes) -> None:
    upload = ResumeUpload(filename=filename, content=content)

    with pytest.raises(StreamlitServiceError, match="corrupted"):
        rank_uploaded_resumes("Python developer", [upload])


def test_rejects_empty_upload_collection() -> None:
    with pytest.raises(StreamlitServiceError, match="at least one"):
        rank_uploaded_resumes("Python developer", [])


def test_upload_metadata_validation_reports_limits_without_parsing() -> None:
    assert validate_upload_metadata("resume.PDF", 1024).is_valid
    assert validate_upload_metadata("resume.txt", 1024).message.startswith("Only PDF")
    assert validate_upload_metadata("resume.docx", 0).message == "This file is empty."
    assert validate_upload_metadata("resume.pdf", MAX_RESUME_SIZE_BYTES + 1).message == (
        "Each resume must be no larger than 5 MB."
    )


def test_tied_candidates_keep_upload_order_and_generated_ids() -> None:
    result = rank_uploaded_resumes(
        "Python SQL",
        [
            _upload("first.docx", "Skills", "Python SQL"),
            _upload("second.docx", "Skills", "Python SQL"),
        ],
    )

    assert [
        (candidate.candidate_id, candidate.filename, candidate.rank)
        for candidate in result.ranking
    ] == [
        ("CAND-001", "first.docx", 1),
        ("CAND-002", "second.docx", 2),
    ]


def test_ranking_is_deterministic_for_identical_upload_inputs() -> None:
    uploads = [
        _upload("first.docx", "Skills", "Python SQL"),
        _upload("second.docx", "Skills", "Python SQL"),
    ]
    first = rank_uploaded_resumes("Python SQL", uploads)
    repeated = rank_uploaded_resumes("Python SQL", uploads)

    def signature(result):
        return [
            (
                item.candidate_id,
                item.rank,
                item.final_score,
                item.text_similarity,
                item.skill_coverage,
                item.matched_skills,
                item.missing_skills,
            )
            for item in result.ranking
        ]

    assert signature(first) == signature(repeated)


def test_csv_export_contains_rank_fields_without_resume_text() -> None:
    result = rank_uploaded_resumes(
        "Python SQL",
        [_upload("resume.docx", "Skills", "Python SQL")],
    )

    rows = list(csv.DictReader(StringIO(ranking_to_csv(result))))

    assert len(rows) == 1
    assert rows[0]["candidate_id"] == "CAND-001"
    assert rows[0]["filename"] == "resume.docx"
    assert rows[0]["review_required"] == "True"
    assert rows[0]["final_score"].count(".") == 1
    assert len(rows[0]["final_score"].split(".")[1]) == 2
    assert rows[0]["matched_skill_count"] == "2"
    assert "Python SQL" not in rows[0].values()
    assert RANKING_CSV_FILENAME == "TalentMatch_AI_Candidate_Ranking.csv"


def test_csv_export_neutralizes_spreadsheet_formula_filenames() -> None:
    result = rank_uploaded_resumes(
        "Python SQL",
        [_upload("=SUM(1,1).docx", "Skills", "Python SQL")],
    )

    rows = list(csv.DictReader(StringIO(ranking_to_csv(result))))

    assert rows[0]["filename"] == "'=SUM(1,1).docx"


@pytest.mark.parametrize(
    ("score", "expected_band"),
    [
        (100, "Strong evidence"),
        (70, "Strong evidence"),
        (69.99, "Moderate evidence"),
        (40, "Moderate evidence"),
        (39.99, "Limited evidence"),
        (0, "Limited evidence"),
    ],
)
def test_score_bands_are_display_only_labels(score: float, expected_band: str) -> None:
    assert score_band(score) == expected_band


@pytest.mark.parametrize(
    ("first_id", "second_id", "message"),
    [
        ("CAND-001", "CAND-001", "two different"),
        ("CAND-001", "CAND-003", "current ranking"),
    ],
)
def test_candidate_comparison_rejects_duplicate_or_unknown_ids(
    first_id: str, second_id: str, message: str
) -> None:
    with pytest.raises(StreamlitServiceError, match=message):
        validate_comparison_ids(first_id, second_id, ["CAND-001", "CAND-002"])


def test_candidate_comparison_accepts_two_distinct_ranked_ids() -> None:
    assert validate_comparison_ids(
        "CAND-001", "CAND-002", ["CAND-001", "CAND-002"]
    ) == ("CAND-001", "CAND-002")
