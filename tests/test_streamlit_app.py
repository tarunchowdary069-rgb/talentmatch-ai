"""UI-level safeguards for the TalentMatch AI Streamlit dashboard."""

import ast
from pathlib import Path

from streamlit.testing.v1 import AppTest

from app.schemas import (
    DEFAULT_METHODOLOGY,
    CandidateRankingResponse,
    RankingResponse,
)

APP_PATH = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


def _run_app() -> AppTest:
    """Run the standalone Streamlit page without starting an HTTP service."""
    return AppTest.from_file(str(APP_PATH)).run(timeout=30)


def _sample_result() -> RankingResponse:
    """Build two safe candidates to exercise the ranked-results dashboard."""
    candidates = [
        CandidateRankingResponse(
            candidate_id="CAND-001",
            rank=1,
            filename="resume-001.docx",
            final_score=82.5,
            text_similarity=90,
            skill_coverage=65,
            matched_skills=["Python", "SQL"],
            missing_skills=["Power BI"],
            candidate_skills=["Python", "SQL", "Tableau"],
            review_required=True,
        ),
        CandidateRankingResponse(
            candidate_id="CAND-002",
            rank=2,
            filename="resume-002.pdf",
            final_score=38.25,
            text_similarity=45,
            skill_coverage=22.5,
            matched_skills=["SQL"],
            missing_skills=["Power BI", "Python"],
            candidate_skills=["SQL"],
            review_required=True,
        ),
    ]
    return RankingResponse(
        job_skills=["Power BI", "Python", "SQL"],
        warnings=[],
        ranking=candidates,
        human_review_required=True,
        methodology=DEFAULT_METHODOLOGY,
    )


def test_ranking_requires_human_review_acknowledgement() -> None:
    app = _run_app()

    next(button for button in app.button if button.label == "Analyze resumes").click()
    app.run(timeout=30)

    assert any("Acknowledge the human-review requirement" in item.value for item in app.error)


def test_ranked_dashboard_shows_evidence_controls_and_textual_score_bands() -> None:
    app = _run_app()
    app.session_state["ranking_result"] = _sample_result()
    app.run(timeout=30)

    assert not app.exception
    assert len(app.selectbox) == 2
    assert len(app.get("download_button")) == 1
    assert any(
        item.label == "Download candidate ranking CSV"
        for item in app.get("download_button")
    )
    assert len(app.expander) >= 3
    assert len(app.dataframe) >= 1


def test_dashboard_has_no_protected_candidate_fields_or_localhost_dependency() -> None:
    source = APP_PATH.read_text(encoding="utf-8")
    syntax_tree = ast.parse(source)
    imported_modules = {
        alias.name.split(".", maxsplit=1)[0]
        for node in ast.walk(syntax_tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    imported_modules.update(
        node.module.split(".", maxsplit=1)[0]
        for node in ast.walk(syntax_tree)
        if isinstance(node, ast.ImportFrom) and node.module
    )
    assert "requests" not in imported_modules
    assert "localhost" not in source.casefold()

    candidate_fields = set(CandidateRankingResponse.model_fields)
    protected_fields = {
        "name",
        "age",
        "gender",
        "address",
        "religion",
        "marital_status",
        "race",
        "ethnicity",
        "disability",
    }
    assert candidate_fields.isdisjoint(protected_fields)
