"""UI-level safeguards for the TalentMatch AI Streamlit dashboard."""

import ast
from pathlib import Path

from streamlit.proto.TextInput_pb2 import TextInput
from streamlit.testing.v1 import AppTest

from app.parsers import MAX_RESUME_SIZE_BYTES
from app.schemas import (
    DEFAULT_METHODOLOGY,
    CandidateRankingResponse,
    RankingResponse,
)

APP_PATH = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
AUTHENTICATION_KEY = "talentmatch_authenticated"


def _run_app(authenticated: bool = True) -> AppTest:
    """Run the standalone page without starting an HTTP service."""
    app = AppTest.from_file(str(APP_PATH))
    if authenticated:
        app.session_state[AUTHENTICATION_KEY] = True
    return app.run(timeout=30)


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


def test_analyze_requires_a_valid_upload_and_human_review_acknowledgement() -> None:
    app = _run_app()
    analyze_button = next(
        button for button in app.button if button.label == "Analyze resumes"
    )
    assert analyze_button.disabled

    app.get("file_uploader")[0].set_value(
        ("synthetic.pdf", b"synthetic upload bytes", "application/pdf")
    )
    app.run(timeout=30)
    assert next(
        button for button in app.button if button.label == "Analyze resumes"
    ).disabled

    app.checkbox[0].check()
    app.run(timeout=30)
    assert not next(
        button for button in app.button if button.label == "Analyze resumes"
    ).disabled


def test_upload_table_labels_rejected_and_oversized_files() -> None:
    app = _run_app()
    app.get("file_uploader")[0].set_value(
        [
            ("resume.txt", b"unsupported", "text/plain"),
            (
                "oversized.pdf",
                b"x" * (MAX_RESUME_SIZE_BYTES + 1),
                "application/pdf",
            ),
        ]
    )
    app.run(timeout=30)

    statuses = app.dataframe[0].value["Status"].tolist()
    assert statuses[0].startswith("✕ Rejected")
    assert statuses[1].startswith("⚠ Oversized")
    assert next(
        button for button in app.button if button.label == "Analyze resumes"
    ).disabled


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


def test_methodology_and_responsible_use_are_collapsed_by_default() -> None:
    app = _run_app()

    expanders = {expander.label: expander for expander in app.expander}
    assert expanders["Responsible use"].proto.expanded is False
    assert expanders["Methodology and Responsible AI"].proto.expanded is False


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
    assert "use_container_width" not in source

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


def test_custom_styles_support_both_themes_without_destructive_primary_color() -> None:
    source = APP_PATH.read_text(encoding="utf-8")
    assert "@media (prefers-color-scheme: light)" in source
    assert "@media (prefers-color-scheme: dark)" in source
    assert ".st-key-analyze_resumes button" in source
    assert "background: #2563EB;" in source
    assert "background: #1D4ED8;" in source
    assert "#FF4B4B" not in source.upper()
    assert '[data-testid="stFileUploaderDropzone"]' not in source


def test_missing_access_configuration_stops_before_protected_content(
    monkeypatch,
) -> None:
    monkeypatch.delenv("TALENTMATCH_ACCESS_PASSWORD", raising=False)
    app = _run_app(authenticated=False)

    assert any(
        "Application access is not configured." in item.value for item in app.error
    )
    assert not app.get("file_uploader")
    assert not any(item.label == "Job description" for item in app.text_area)
    assert AUTHENTICATION_KEY not in app.session_state


def test_correct_password_authenticates_and_renders_dashboard(monkeypatch) -> None:
    monkeypatch.setenv("TALENTMATCH_ACCESS_PASSWORD", "test-only-pässword")
    app = _run_app(authenticated=False)

    app.text_input[0].set_value("test-only-pässword")
    next(button for button in app.button if button.label == "Sign in").click()
    app.run(timeout=30)

    assert app.session_state[AUTHENTICATION_KEY] is True
    assert any(item.label == "Job description" for item in app.text_area)
    assert app.get("file_uploader")
    assert app.session_state.get("talentmatch_login_password", "") == ""


def test_streamlit_secret_takes_precedence_over_environment_fallback(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        "streamlit.secrets",
        {"TALENTMATCH_ACCESS_PASSWORD": "secret-password"},
    )
    monkeypatch.setenv("TALENTMATCH_ACCESS_PASSWORD", "environment-password")
    app = _run_app(authenticated=False)

    app.text_input[0].set_value("secret-password")
    next(button for button in app.button if button.label == "Sign in").click()
    app.run(timeout=30)

    assert app.session_state[AUTHENTICATION_KEY] is True


def test_incorrect_password_does_not_render_protected_content(monkeypatch) -> None:
    monkeypatch.setenv("TALENTMATCH_ACCESS_PASSWORD", "test-only-secret")
    app = _run_app(authenticated=False)

    app.text_input[0].set_value("incorrect")
    next(button for button in app.button if button.label == "Sign in").click()
    app.run(timeout=30)

    assert app.session_state.get(AUTHENTICATION_KEY) is not True
    assert any("Incorrect password." in item.value for item in app.error)
    assert not app.get("file_uploader")
    assert not any(item.label == "Job description" for item in app.text_area)
    assert app.text_input[0].value == ""


def test_login_uses_a_password_input(monkeypatch) -> None:
    monkeypatch.setenv("TALENTMATCH_ACCESS_PASSWORD", "test-only-secret")
    app = _run_app(authenticated=False)

    assert len(app.text_input) == 1
    assert app.text_input[0].proto.type == TextInput.PASSWORD
    assert any(button.label == "Sign in" for button in app.button)


def test_sign_out_clears_authentication_ranking_and_upload_state() -> None:
    app = AppTest.from_file(str(APP_PATH))
    app.session_state[AUTHENTICATION_KEY] = True
    app.session_state["ranking_result"] = _sample_result()
    app.run(timeout=30)

    app.get("file_uploader")[0].set_value(
        ("synthetic.pdf", b"synthetic upload bytes", "application/pdf")
    )
    app.run(timeout=30)
    next(button for button in app.button if button.label == "Sign out").click()
    app.run(timeout=30)

    assert app.session_state[AUTHENTICATION_KEY] is False
    assert "ranking_result" not in app.session_state
    assert "resume_uploads" not in app.session_state
    assert not app.get("file_uploader")
    assert not any(item.label == "Job description" for item in app.text_area)


def test_source_has_no_literal_password_assignment_or_localhost_dependency() -> None:
    source = APP_PATH.read_text(encoding="utf-8")
    syntax_tree = ast.parse(source)
    for node in ast.walk(syntax_tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = {
                target.id.casefold()
                for target in targets
                if isinstance(target, ast.Name)
            }
            password_values = {
                name for name in names if "password" in name and not name.endswith("_key")
            }
            if password_values:
                assert not (
                    isinstance(node.value, ast.Constant)
                    and isinstance(node.value.value, str)
                )
    assert "localhost" not in source.casefold()
