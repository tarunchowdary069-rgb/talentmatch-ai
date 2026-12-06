"""Premium, in-process Streamlit dashboard for explainable resume ranking."""

import hashlib
import hmac
import html
import os
from statistics import median
import sys
from pathlib import Path

import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.parsers import MAX_RESUME_SIZE_BYTES
from app.schemas import RankingResponse
from app.skills import SkillExtractionError, extract_skills
from app.streamlit_service import (
    MAX_RESUMES_PER_REQUEST,
    RANKING_CSV_FILENAME,
    ResumeUpload,
    StreamlitServiceError,
    load_sample_job_description,
    rank_uploaded_resumes,
    ranking_to_csv,
    score_band,
    validate_comparison_ids,
    validate_upload_metadata,
)

RESPONSIBLE_USE_NOTICE = (
    "Decision-support prototype only. Candidate rankings require meaningful "
    "human review and must not be used as automatic hiring decisions."
)
ACKNOWLEDGEMENT_LABEL = (
    "I understand this tool supports human review and does not make hiring decisions."
)
AUTHENTICATION_KEY = "talentmatch_authenticated"
LOGIN_PASSWORD_KEY = "talentmatch_login_password"

st.set_page_config(
    page_title="TalentMatch AI | Resume Intelligence",
    layout="wide",
)

@st.cache_data(show_spinner=False)
def _load_sample_description() -> str:
    """Cache only the static, synthetic sample job description."""
    return load_sample_job_description()


def _configured_access_password() -> str | None:
    """Read the access password from Streamlit Secrets or the local environment."""
    try:
        configured_password = st.secrets["TALENTMATCH_ACCESS_PASSWORD"]
    except (KeyError, StreamlitSecretNotFoundError):
        configured_password = None
    if not isinstance(configured_password, str) or not configured_password:
        configured_password = os.getenv("TALENTMATCH_ACCESS_PASSWORD")
    if not isinstance(configured_password, str) or not configured_password:
        return None
    return configured_password


def _inject_login_styles() -> None:
    """Style only the restricted-access screen while inheriting widget themes."""
    st.markdown(
        """
        <style>
        .tm-login {
            max-width: 720px;
            margin: clamp(1.5rem, 8vh, 5rem) auto 1rem;
            padding: clamp(1.25rem, 4vw, 2.5rem);
            border: 1px solid var(--border-color, #D9E1EC);
            border-radius: 16px;
            background: var(--secondary-background-color, #FFFFFF);
            color: var(--text-color, #172033);
        }
        .tm-login h1 {
            margin: 0;
            color: #2563EB;
            font-size: clamp(1.8rem, 7vw, 2.6rem);
            line-height: 1.1;
        }
        .tm-login .tm-login-subtitle {
            margin: .35rem 0 1rem;
            font-size: clamp(1rem, 4vw, 1.3rem);
            font-weight: 650;
        }
        .tm-login .tm-login-description {
            margin: 0;
            color: var(--text-color, #172033);
            line-height: 1.5;
        }
        @media (prefers-color-scheme: light) {
            .tm-login {
                --border-color: #D9E1EC;
                --secondary-background-color: #FFFFFF;
                --text-color: #172033;
            }
        }
        @media (prefers-color-scheme: dark) {
            .tm-login {
                --border-color: #334155;
                --secondary-background-color: #111C2E;
                --text-color: #F3F7FC;
            }
        }
        @media (max-width: 480px) {
            .tm-login { margin: 1rem auto; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _process_login_attempt(configured_password: str) -> None:
    """Compare the submitted value and clear its widget state before rerunning."""
    submitted_password = st.session_state.get(LOGIN_PASSWORD_KEY, "")
    if hmac.compare_digest(
        submitted_password.encode("utf-8"),
        configured_password.encode("utf-8"),
    ):
        st.session_state[AUTHENTICATION_KEY] = True
        st.session_state.pop("talentmatch_login_error", None)
    else:
        st.session_state["talentmatch_login_error"] = True
    st.session_state[LOGIN_PASSWORD_KEY] = ""


def _render_login(configured_password: str) -> None:
    """Render a password form and authenticate without retaining credentials."""
    _inject_login_styles()
    st.markdown(
        """
        <section class="tm-login" aria-labelledby="talentmatch-login-title">
          <h1 id="talentmatch-login-title">TalentMatch AI</h1>
          <p class="tm-login-subtitle">Explainable Resume Intelligence</p>
          <p class="tm-login-description">Access to this workspace is restricted.</p>
        </section>
        """,
        unsafe_allow_html=True,
    )
    with st.form("talentmatch_login_form", clear_on_submit=True):
        st.text_input(
            "Password",
            type="password",
            key=LOGIN_PASSWORD_KEY,
            autocomplete="current-password",
        )
        st.form_submit_button(
            "Sign in",
            width="stretch",
            on_click=_process_login_attempt,
            args=(configured_password,),
        )
    if st.session_state.pop("talentmatch_login_error", False):
        st.error("Incorrect password.")


def _clear_protected_session_state() -> None:
    """Clear authentication, resume uploads, and derived dashboard state."""
    st.session_state[AUTHENTICATION_KEY] = False
    for key in (
        LOGIN_PASSWORD_KEY,
        "talentmatch_login_error",
        "ranking_result",
        "ranking_error",
        "resume_uploads",
        "job_description",
        "job_skills",
        "job_skills_digest",
        "job_skills_error",
        "human_review_acknowledged",
        "comparison_first_candidate",
        "comparison_second_candidate",
        "sample_job_error",
    ):
        st.session_state.pop(key, None)


def _invalidate_ranking() -> None:
    """Discard stale results when role or file inputs change."""
    st.session_state["ranking_result"] = None
    st.session_state["ranking_error"] = None


def _inject_styles() -> None:
    """Style authored content and the single branded primary action."""
    st.markdown(
        """
        <style>
        .tm-hero {
            padding: clamp(1rem, 2.8vw, 1.8rem);
            border: 1px solid #334155;
            border-radius: 14px;
            margin-bottom: .65rem;
        }
        .tm-hero .tm-eyebrow {
            margin: 0 0 .3rem;
            color: #BAE6FD;
            font-size: .74rem;
            font-weight: 700;
            letter-spacing: .12em;
            text-transform: uppercase;
        }
        .tm-hero h1 {
            margin: 0;
            color: #FFFFFF;
            font-size: clamp(1.8rem, 4vw, 2.65rem);
            line-height: 1.08;
            letter-spacing: -.035em;
        }
        .tm-hero .tm-subtitle {
            margin: .35rem 0 .4rem;
            color: #EAF3FF;
            font-size: clamp(1rem, 2vw, 1.3rem);
            font-weight: 650;
        }
        .tm-hero .tm-description {
            max-width: 850px;
            margin: 0;
            color: #E4EDF7;
            line-height: 1.45;
        }
        .tm-badges {
            display: flex;
            flex-wrap: wrap;
            gap: .4rem;
            margin-top: .7rem;
        }
        .tm-badge {
            display: inline-flex;
            align-items: center;
            min-height: 1.75rem;
            padding: .25rem .65rem;
            border: 1px solid rgba(186, 230, 253, .48);
            border-radius: 999px;
            background: rgba(255, 255, 255, .09);
            color: #F8FAFC;
            font-size: .78rem;
            font-weight: 650;
        }
        .tm-responsible {
            margin: .5rem 0 .75rem;
            padding: .55rem .8rem;
            border: 1px solid #F4B740;
            border-left: 4px solid #F4B740;
            border-radius: 9px;
            background: #FFF7E6;
            color: #5C3B00;
            line-height: 1.4;
        }
        .tm-responsible p { margin: 0; }
        .tm-progress {
            margin: .25rem 0 .8rem;
        }
        .tm-progress-list {
            display: flex;
            align-items: stretch;
            gap: .45rem;
        }
        .tm-progress-step {
            display: flex;
            flex: 1 1 0;
            min-width: 0;
            align-items: center;
            justify-content: space-between;
            gap: .45rem;
            padding: .42rem .6rem;
            border: 1px solid var(--tm-progress-border, #D9E1EC);
            border-radius: 8px;
            background: var(--tm-progress-surface, #FFFFFF);
            color: var(--tm-progress-text, #172033);
            line-height: 1.25;
        }
        .tm-step-current {
            border-color: #2563EB;
            box-shadow: inset 0 0 0 1px #2563EB;
        }
        .tm-progress-label {
            min-width: 0;
            font-weight: 650;
            overflow-wrap: anywhere;
        }
        .tm-progress-state {
            flex: 0 0 auto;
            font-size: .75rem;
            color: var(--tm-progress-text, #172033);
        }
        .tm-step-current .tm-progress-state { color: #2563EB; font-weight: 700; }
        .tm-skill-list {
            display: flex;
            max-width: 100%;
            flex-wrap: wrap;
            gap: .4rem;
        }
        .tm-skill {
            display: inline-flex;
            max-width: 100%;
            padding: .3rem .55rem;
            border: 1px solid var(--tm-skill-border, #D9E1EC);
            border-radius: 999px;
            background: var(--tm-skill-surface, #FFFFFF);
            color: var(--tm-skill-text, #172033);
            font-size: .83rem;
            font-weight: 650;
            overflow-wrap: anywhere;
        }
        .st-key-analyze_resumes button:enabled {
            background: #2563EB;
            border-color: #2563EB;
            color: #FFFFFF;
        }
        .st-key-analyze_resumes button:hover:enabled {
            background: #1D4ED8;
            border-color: #1D4ED8;
            color: #FFFFFF;
        }
        .st-key-analyze_resumes button:focus-visible {
            outline: 3px solid #38BDF8;
            outline-offset: 3px;
        }
        .st-key-analyze_resumes button:disabled {
            background: transparent;
            color: inherit;
            opacity: 1;
        }
        @media (prefers-color-scheme: light) {
            .tm-hero {
                background: #0F2747;
                color: #FFFFFF;
            }
            .tm-responsible {
                background: #FFF7E6;
                color: #5C3B00;
                border-color: #F4B740;
            }
            .tm-badge {
                border-color: rgba(186, 230, 253, .48);
                background: rgba(255, 255, 255, .09);
                color: #F8FAFC;
            }
            .tm-progress-step {
                --tm-progress-surface: var(--secondary-background-color, #FFFFFF);
                --tm-progress-text: var(--text-color, #172033);
                --tm-progress-border: var(--border-color, #D9E1EC);
            }
            .tm-skill {
                --tm-skill-surface: var(--secondary-background-color, #FFFFFF);
                --tm-skill-text: var(--text-color, #172033);
                --tm-skill-border: var(--border-color, #D9E1EC);
            }
        }
        @media (prefers-color-scheme: dark) {
            .tm-hero {
                background: #111C2E;
                color: #F3F7FC;
            }
            .tm-responsible {
                background: #FFF7E6;
                color: #5C3B00;
                border-color: #F4B740;
            }
            .tm-badge {
                border-color: rgba(186, 230, 253, .48);
                background: rgba(255, 255, 255, .09);
                color: #F8FAFC;
            }
            .tm-progress-step {
                --tm-progress-surface: var(--secondary-background-color, #111C2E);
                --tm-progress-text: var(--text-color, #F3F7FC);
                --tm-progress-border: var(--border-color, #334155);
            }
            .tm-step-current .tm-progress-state { color: #93C5FD; }
            .tm-skill {
                --tm-skill-surface: var(--secondary-background-color, #111C2E);
                --tm-skill-text: var(--text-color, #F3F7FC);
                --tm-skill-border: var(--border-color, #334155);
            }
        }
        @media (max-width: 767px) {
            .tm-progress-list { flex-direction: column; gap: .3rem; }
            .tm-progress-step { padding: .38rem .55rem; }
            .tm-hero { padding: 1rem; }
            .tm-responsible { margin: .4rem 0 .65rem; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _detected_job_skills(job_description: str) -> tuple[list[str], str | None]:
    """Reuse session-local skill results when only unrelated widgets change."""
    if not job_description.strip():
        return [], None
    digest = hashlib.sha256(job_description.encode("utf-8")).hexdigest()
    if st.session_state.get("job_skills_digest") != digest:
        try:
            st.session_state["job_skills"] = extract_skills(job_description)
            st.session_state["job_skills_error"] = None
        except SkillExtractionError as error:
            st.session_state["job_skills"] = []
            st.session_state["job_skills_error"] = str(error)
        st.session_state["job_skills_digest"] = digest
    return (
        st.session_state.get("job_skills", []),
        st.session_state.get("job_skills_error"),
    )


def _render_progress(
    job_description: str,
    result: RankingResponse | None,
) -> None:
    """Render a compact, responsive workflow status indicator."""
    if result is not None:
        current_step = 3
    elif not job_description.strip():
        current_step = 1
    else:
        current_step = 2
    steps = ("Define role", "Upload resumes", "Review evidence", "Export decisions")
    progress_items = []
    for index, label in enumerate(steps, start=1):
        state = (
            "Complete"
            if index < current_step
            else "Current"
            if index == current_step
            else "Upcoming"
        )
        class_name = (
            "tm-progress-step tm-step-current"
            if index == current_step
            else "tm-progress-step"
        )
        aria_current = ' aria-current="step"' if index == current_step else ""
        progress_items.append(
            f'<div class="{class_name}" role="listitem"'
            f"{aria_current}>"
            f'<span class="tm-progress-label">{index}. {html.escape(label)}</span>'
            f'<span class="tm-progress-state">{state}</span></div>'
        )
    st.markdown(
        '<nav class="tm-progress" aria-label="Workflow progress">'
        '<div class="tm-progress-list" role="list">'
        + "".join(progress_items)
        + "</div></nav>",
        unsafe_allow_html=True,
    )


def _render_job_skills(skills: list[str], error: str | None) -> None:
    """Render detected required skills as readable text and visual chips."""
    st.caption(f"{len(skills)} required skills detected.")
    if error:
        st.warning(f"Required skills could not be detected: {error}")
    elif not skills:
        st.info("Enter role requirements to see detected skills.")
    else:
        skill_chips = "".join(
            f'<span class="tm-skill">{html.escape(skill)}</span>' for skill in skills
        )
        st.markdown(
            f'<div class="tm-skill-list" aria-label="Detected required skills">{skill_chips}</div>',
            unsafe_allow_html=True,
        )
        st.caption("Detected from the role description; review the list before analysis.")


def _render_ranking(result: RankingResponse) -> None:
    """Render result metrics, accessible evidence, comparison, and CSV export."""
    candidates = result.ranking
    scores = [candidate.final_score for candidate in candidates]
    st.markdown("## Ranking overview")
    metric_columns = st.columns(4, gap="medium")
    metric_columns[0].metric("Candidates analysed", str(len(candidates)))
    metric_columns[1].metric("Required skills detected", str(len(result.job_skills)))
    highest_score = max(scores)
    metric_columns[2].metric("Highest evidence score", f"{highest_score:.2f} / 100")
    metric_columns[3].metric("Median score", f"{median(scores):.2f} / 100")
    st.caption(
        "Evidence bands are descriptive only: Strong evidence (70.00-100.00), "
        "Moderate evidence (40.00-69.99), Limited evidence (0.00-39.99). "
        "They are not hiring recommendations."
    )

    st.markdown("## Candidate ranking")
    table_rows = [
        {
            "Rank": candidate.rank,
            "Candidate ID": candidate.candidate_id,
            "Filename": candidate.filename,
            "Final score": f"{candidate.final_score:.2f}",
            "Evidence band": score_band(candidate.final_score),
            "Text similarity": f"{candidate.text_similarity:.2f}",
            "Skill coverage": f"{candidate.skill_coverage:.2f}",
            "Matched-skill count": len(candidate.matched_skills),
            "Review required": "Yes - human review required",
        }
        for candidate in candidates
    ]
    st.dataframe(
        table_rows,
        hide_index=True,
        height=min(460, 92 + len(table_rows) * 44),
        width="stretch",
        alt=(
            "Candidate ranking with generated IDs, filenames, scores formatted "
            "to two decimal places, evidence bands, matched-skill counts, and "
            "human-review status."
        ),
    )

    st.markdown("## Component scores")
    st.caption(
        "All scores are on a 0-100 scale. The chart shows the final score and "
        "both explainable components for each generated candidate ID."
    )
    chart_rows = [
        {
            "Candidate ID": candidate.candidate_id,
            "Final score": round(candidate.final_score, 2),
            "Text similarity": round(candidate.text_similarity, 2),
            "Skill coverage": round(candidate.skill_coverage, 2),
        }
        for candidate in candidates
    ]
    st.bar_chart(
        chart_rows,
        x="Candidate ID",
        y=["Final score", "Text similarity", "Skill coverage"],
        horizontal=True,
        sort=False,
        stack=False,
        height=360,
        width="stretch",
        alt=(
            "Grouped horizontal bars compare final score, TF-IDF text similarity, "
            "and required-skill coverage by candidate ID."
        ),
    )

    st.markdown("## Candidate evidence")
    st.caption("Full resume text is never displayed in this dashboard.")
    for candidate in candidates:
        band = score_band(candidate.final_score)
        with st.expander(
            f"{candidate.candidate_id} - {band} - rank {candidate.rank}",
            key=f"candidate_details_{candidate.candidate_id}",
        ):
            st.text(f"Filename: {candidate.filename}")
            detail_columns = st.columns(3, gap="small")
            detail_columns[0].metric("Final score", f"{candidate.final_score:.2f} / 100")
            detail_columns[1].metric(
                "Text similarity", f"{candidate.text_similarity:.2f} / 100"
            )
            detail_columns[2].metric(
                "Skill coverage", f"{candidate.skill_coverage:.2f} / 100"
            )
            st.markdown("**Matched required skills**")
            st.write(", ".join(candidate.matched_skills) or "None detected")
            st.markdown("**Missing required skills**")
            st.write(", ".join(candidate.missing_skills) or "None")
            st.markdown("**Candidate skills**")
            st.write(", ".join(candidate.candidate_skills) or "None detected")
            st.markdown("**How to read these component scores**")
            st.write(
                "Text similarity is TF-IDF cosine similarity. Skill coverage is "
                "the share of detected required skills found in this resume. "
                "Final score combines 70% text similarity and 30% skill coverage."
            )
            st.info(
                "Human review required. This evidence is not a hiring decision "
                "or recommendation."
            )

    st.markdown("## Compare candidates")
    candidate_ids = [candidate.candidate_id for candidate in candidates]
    if len(candidate_ids) < 2:
        st.info("At least two ranked candidates are needed for comparison.")
    else:
        selector_columns = st.columns(2, gap="medium")
        first_id = selector_columns[0].selectbox(
            "First candidate ID",
            candidate_ids,
            index=0,
            key="comparison_first_candidate",
            width="stretch",
            help="Choose the first candidate to compare. IDs are generated per request.",
        )
        second_options = [candidate_id for candidate_id in candidate_ids if candidate_id != first_id]
        if st.session_state.get("comparison_second_candidate") not in second_options:
            st.session_state["comparison_second_candidate"] = second_options[0]
        second_id = selector_columns[1].selectbox(
            "Second candidate ID",
            second_options,
            key="comparison_second_candidate",
            width="stretch",
            help="Choose a different candidate ID for side-by-side evidence.",
        )
        try:
            first_id, second_id = validate_comparison_ids(
                first_id, second_id, candidate_ids
            )
        except StreamlitServiceError as error:
            st.error(str(error))
        else:
            by_id = {candidate.candidate_id: candidate for candidate in candidates}
            comparison_columns = st.columns(2, gap="medium")
            for column, candidate_id in zip(
                comparison_columns, (first_id, second_id), strict=True
            ):
                candidate = by_id[candidate_id]
                with column:
                    with st.container(border=True):
                        st.markdown(f"### {candidate.candidate_id}")
                        st.text(f"Filename: {candidate.filename}")
                        st.caption(score_band(candidate.final_score))
                        st.metric("Final score", f"{candidate.final_score:.2f} / 100")
                        st.metric(
                            "Text similarity",
                            f"{candidate.text_similarity:.2f} / 100",
                        )
                        st.metric(
                            "Skill coverage",
                            f"{candidate.skill_coverage:.2f} / 100",
                        )
                        st.markdown("**Matched skills**")
                        st.write(", ".join(candidate.matched_skills) or "None detected")
                        st.markdown("**Missing skills**")
                        st.write(", ".join(candidate.missing_skills) or "None")

    st.download_button(
        "Download candidate ranking CSV",
        data=ranking_to_csv(result),
        file_name=RANKING_CSV_FILENAME,
        mime="text/csv",
        width="stretch",
        help="Exports ranking evidence and scores for qualified human review.",
    )


def _render_responsible_use() -> None:
    """Keep the full responsible-use requirement available without dominating."""
    with st.expander("Responsible use", expanded=False):
        st.write(RESPONSIBLE_USE_NOTICE)
        st.write(
            "Every candidate assessment requires meaningful human review. "
            "Do not use the system to make or automate hiring decisions."
        )


def _render_methodology() -> None:
    """Make scoring, privacy commitments, and extraction limitations inspectable."""
    with st.expander("Methodology and Responsible AI", expanded=False):
        st.markdown("### Scoring methodology")
        st.markdown(
            "- **70% TF-IDF text similarity:** cosine similarity between the job "
            "description and each resume.\n"
            "- **30% required-skill coverage:** matched required skills divided "
            "by the detected required skills.\n"
            "- Component and final scores are clamped to 0-100. Display evidence "
            "bands do not change the score or ranking."
        )
        st.markdown("### Privacy and responsible use")
        st.write(
            "Generated candidate IDs are used by the scoring pipeline. Filenames "
            "are shown only to help a reviewer identify an uploaded document; "
            "they do not affect scoring. Protected personal attributes are not "
            "inferred, displayed, or used."
        )
        st.markdown("### Limitations")
        st.write(
            "Keyword and phrase matching can miss equivalent wording or context. "
            "PDF and DOCX layout extraction may not preserve every table, column, "
            "or visual cue. A missing skill means it was not detected, not that "
            "the candidate lacks it. This synthetic prototype is not validated "
            "for production hiring."
        )


if st.session_state.get(AUTHENTICATION_KEY) is not True:
    access_password = _configured_access_password()
    if access_password is None:
        st.error("Application access is not configured.")
        st.stop()
    _render_login(access_password)
    st.stop()

if st.sidebar.button("Sign out", key="talentmatch_sign_out"):
    _clear_protected_session_state()
    st.rerun()


if "ranking_result" not in st.session_state:
    st.session_state["ranking_result"] = None
if "ranking_error" not in st.session_state:
    st.session_state["ranking_error"] = None
if "job_description" not in st.session_state:
    try:
        st.session_state["job_description"] = _load_sample_description()
    except StreamlitServiceError as error:
        st.session_state["job_description"] = ""
        st.session_state["sample_job_error"] = str(error)

_inject_styles()
st.markdown(
    """
    <section class="tm-hero" aria-labelledby="talentmatch-title">
      <p class="tm-eyebrow">Talent analytics workspace</p>
      <h1 id="talentmatch-title">TalentMatch AI</h1>
      <p class="tm-subtitle">Explainable Resume Intelligence</p>
      <p class="tm-description">Compare role-related evidence using transparent text similarity and skill coverage.</p>
      <div class="tm-badges" role="list" aria-label="Methodology safeguards">
        <span class="tm-badge" role="listitem">TF-IDF</span>
        <span class="tm-badge" role="listitem">Skill Coverage</span>
        <span class="tm-badge" role="listitem">Human Review</span>
      </div>
    </section>
    """,
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="tm-responsible" role="note">'
    "<p><strong>Decision-support only.</strong> Rankings require meaningful "
    "human review and must not be used for automatic hiring decisions.</p></div>",
    unsafe_allow_html=True,
)

if error := st.session_state.get("sample_job_error"):
    st.error(f"Sample job description unavailable: {error}")

job_description = st.session_state["job_description"]
job_skills, job_skills_error = _detected_job_skills(job_description)
current_result = st.session_state.get("ranking_result")
st.caption("Application progress")
_render_progress(job_description, current_result)

with st.grid("auto", min_column_width=400, gap="medium") as role_grid:
    with role_grid.cell():
        with st.container(border=True):
            st.markdown("### Define the role")
            job_description = st.text_area(
                "Job description",
                key="job_description",
                height=220,
                width="stretch",
                on_change=_invalidate_ranking,
                help=(
                    "Describe role requirements only. Do not enter applicant names "
                    "or other personal information."
                ),
            )
            st.caption(
                "The description is used to identify role-related text and required skills."
            )
    with role_grid.cell():
        with st.container(border=True):
            st.markdown("### Detected required skills")
            _render_job_skills(job_skills, job_skills_error)

st.markdown("## Resume uploads")
with st.container(border=True):
    st.write(
        "PDF or DOCX · 5 MB maximum per file · 20 files maximum. "
        "Documents are processed in memory and are not saved permanently."
    )
    uploaded_files = st.file_uploader(
        "Select PDF or DOCX resumes",
        accept_multiple_files=True,
        max_upload_size=5,
        width="stretch",
        key="resume_uploads",
        on_change=_invalidate_ranking,
        help=(
            "Only PDF or DOCX files can be analyzed. Other formats are marked "
            "rejected; generated candidate IDs are used for scoring."
        ),
    ) or []
    st.caption(
        f"{len(uploaded_files)} selected · maximum {MAX_RESUMES_PER_REQUEST} resumes."
    )

    upload_validations = [
        (upload, validate_upload_metadata(upload.name, upload.size))
        for upload in uploaded_files
    ]
    valid_uploads = [
        upload for upload, validation in upload_validations if validation.is_valid
    ]
    over_request_limit = len(uploaded_files) > MAX_RESUMES_PER_REQUEST
    result = st.session_state.get("ranking_result")
    if uploaded_files:
        validation_rows = []
        for upload, validation in upload_validations:
            if over_request_limit:
                status = (
                    f"✕ Rejected — request maximum is {MAX_RESUMES_PER_REQUEST} files."
                )
            elif upload.size > MAX_RESUME_SIZE_BYTES:
                status = "⚠ Oversized — 5 MB maximum."
            elif validation.is_valid:
                status = (
                    "✓ Valid — analyzed; human review required."
                    if isinstance(result, RankingResponse)
                    else "✓ Valid — ready for analysis."
                )
            else:
                status = f"✕ Rejected — {validation.message}"
            validation_rows.append(
                {
                    "Filename": upload.name,
                    "Size": f"{upload.size / (1024 * 1024):.2f} MB",
                    "Status": status,
                }
            )
        st.dataframe(
            validation_rows,
            hide_index=True,
            height=min(220, 72 + len(validation_rows) * 36),
            width="stretch",
            alt="Selected resume filenames, file sizes, and text validation status.",
        )
    else:
        st.caption("No documents selected yet.")

    acknowledged = st.checkbox(
        ACKNOWLEDGEMENT_LABEL,
        key="human_review_acknowledged",
        help="Required before the ranking pipeline can run.",
    )
    uploads_are_valid = (
        bool(valid_uploads)
        and len(valid_uploads) == len(uploaded_files)
        and not over_request_limit
    )
    can_analyze = (
        uploads_are_valid
        and acknowledged
        and bool(job_description.strip())
    )
    analyze_clicked = st.button(
        "Analyze resumes",
        type="primary",
        width="stretch",
        key="analyze_resumes",
        disabled=not can_analyze,
        help="Runs the existing 70/30 scoring pipeline after validation.",
    )

    if not can_analyze:
        if not acknowledged:
            st.caption("Select the human-review acknowledgement to enable analysis.")
        elif not job_description.strip():
            st.caption("Enter a job description to enable analysis.")
        elif not uploaded_files or not valid_uploads:
            st.caption("Upload at least one valid PDF or DOCX resume to continue.")
        elif over_request_limit:
            st.caption("Remove files until no more than 20 resumes are selected.")
        elif not uploads_are_valid:
            st.caption("Remove rejected or oversized files before analysis.")

    if analyze_clicked:
        st.session_state["ranking_result"] = None
        st.session_state["ranking_error"] = None
        uploads = [
            ResumeUpload(filename=upload.name, content=upload.getvalue())
            for upload in uploaded_files
        ]
        try:
            st.session_state["ranking_result"] = rank_uploaded_resumes(
                job_description, uploads
            )
        except StreamlitServiceError as error:
            st.session_state["ranking_error"] = str(error)
        else:
            st.rerun()

    if st.session_state.get("ranking_error"):
        st.error(st.session_state["ranking_error"])

result = st.session_state.get("ranking_result")
if isinstance(result, RankingResponse):
    _render_ranking(result)
else:
    st.markdown("## Candidate evidence")
    st.markdown(
        "**Upload resumes**  \n"
        "**Confirm human review**  \n"
        "**Analyze evidence**"
    )

_render_responsible_use()
_render_methodology()
