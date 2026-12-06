"""Premium, in-process Streamlit dashboard for explainable resume ranking."""

import hashlib
import html
from statistics import median
import sys
from pathlib import Path

import streamlit as st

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

st.set_page_config(
    page_title="TalentMatch AI | Resume Intelligence",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def _load_sample_description() -> str:
    """Cache only the static, synthetic sample job description."""
    return load_sample_job_description()


def _invalidate_ranking() -> None:
    """Discard stale results when role or file inputs change."""
    st.session_state["ranking_result"] = None
    st.session_state["ranking_error"] = None


def _inject_styles() -> None:
    """Apply theme-aware brand styling without replacing native controls."""
    st.markdown(
        """
        <style>
        :root {
            --tm-navy: #0F2747;
            --tm-blue: #2563EB;
            --tm-cyan: #38BDF8;
            --tm-background: #F6F8FC;
            --tm-text: #172033;
            --tm-muted: #5F6B7A;
            --tm-border: #D9E1EC;
            --tm-shadow: 0 8px 22px rgba(15, 39, 71, 0.07);
        }
        [data-testid="stAppViewContainer"] {
            background: var(--background-color, var(--tm-background));
            color: var(--text-color, var(--tm-text));
        }
        [data-testid="stMainBlockContainer"] {
            max-width: 1480px;
            padding-top: 1.6rem;
            padding-bottom: 3rem;
        }
        [data-testid="stHeader"] { background: transparent; }
        [data-testid="stVerticalBlockBorderWrapper"] {
            background: var(--secondary-background-color, #FFFFFF);
            border: 1px solid var(--tm-border) !important;
            border-radius: 14px !important;
            box-shadow: var(--tm-shadow);
        }
        .tm-hero {
            padding: clamp(1.35rem, 3.5vw, 2.8rem);
            border: 1px solid rgba(255, 255, 255, 0.16);
            border-radius: 16px;
            background: linear-gradient(115deg, #0F2747 0%, #173D69 72%, #1D4F83 100%);
            color: #FFFFFF;
            margin-bottom: 1rem;
        }
        .tm-hero .tm-eyebrow {
            margin: 0 0 .45rem;
            color: #BAE6FD;
            font-size: .78rem;
            font-weight: 700;
            letter-spacing: .12em;
            text-transform: uppercase;
        }
        .tm-hero h1 {
            margin: 0;
            color: #FFFFFF;
            font-size: clamp(2rem, 4vw, 3rem);
            line-height: 1.08;
            letter-spacing: -.035em;
        }
        .tm-hero .tm-subtitle {
            margin: .55rem 0 .6rem;
            color: #EAF3FF;
            font-size: clamp(1.1rem, 2.2vw, 1.45rem);
            font-weight: 650;
        }
        .tm-hero .tm-description {
            max-width: 850px;
            margin: 0;
            color: #E4EDF7;
            line-height: 1.55;
        }
        .tm-badges {
            display: flex;
            flex-wrap: wrap;
            gap: .55rem;
            margin-top: 1.1rem;
        }
        .tm-badge {
            display: inline-flex;
            align-items: center;
            min-height: 2rem;
            padding: .35rem .75rem;
            border: 1px solid rgba(186, 230, 253, .48);
            border-radius: 999px;
            background: rgba(255, 255, 255, .09);
            color: #F8FAFC;
            font-size: .82rem;
            font-weight: 650;
        }
        .tm-responsible {
            margin: .9rem 0 1.35rem;
            padding: .95rem 1.1rem;
            border: 1px solid #F3C969;
            border-left: 5px solid #D99613;
            border-radius: 12px;
            background: #FEF3C7;
            background: color-mix(in srgb, #FEF3C7 58%, var(--secondary-background-color, #FFFFFF));
            color: #422006;
        }
        .tm-responsible strong { display: block; margin-bottom: .2rem; }
        .tm-responsible p { margin: 0; line-height: 1.5; }
        .tm-step {
            min-height: 4.65rem;
            padding: .72rem .8rem;
            border: 1px solid var(--tm-border);
            border-radius: 12px;
            background: var(--secondary-background-color, #FFFFFF);
        }
        .tm-step-current {
            border-color: var(--tm-blue);
            box-shadow: inset 0 0 0 1px var(--tm-blue);
        }
        .tm-step-label { display: block; font-weight: 700; }
        .tm-step-state { display: block; margin-top: .2rem; color: var(--tm-muted); font-size: .8rem; }
        .tm-skill-list { display: flex; flex-wrap: wrap; gap: .45rem; }
        .tm-skill {
            display: inline-flex;
            padding: .38rem .62rem;
            border: 1px solid #B7D1F8;
            border-radius: 999px;
            background: #EFF6FF;
            color: #123B70;
            font-size: .83rem;
            font-weight: 650;
        }
        [data-testid="stFileUploaderDropzone"] {
            border: 1px dashed var(--tm-border);
            border-radius: 12px;
        }
        button:focus-visible, input:focus-visible, textarea:focus-visible,
        [role="combobox"]:focus-visible {
            outline: 3px solid var(--tm-blue) !important;
            outline-offset: 3px !important;
        }
        @media (prefers-color-scheme: dark) {
            :root {
                --tm-border: #34445B;
                --tm-shadow: 0 8px 22px rgba(0, 0, 0, .24);
            }
            .tm-responsible {
                border-color: #9A6B18;
                background: #342B1A;
                color: #FFF4D6;
            }
            .tm-skill {
                border-color: #315A8B;
                background: #172B45;
                color: #DCEBFF;
            }
        }
        [data-theme="dark"] {
            --tm-border: #34445B;
            --tm-shadow: 0 8px 22px rgba(0, 0, 0, .24);
        }
        [data-theme="dark"] .tm-responsible {
            border-color: #9A6B18;
            background: #342B1A;
            color: #FFF4D6;
        }
        [data-theme="dark"] .tm-skill {
            border-color: #315A8B;
            background: #172B45;
            color: #DCEBFF;
        }
        @media (max-width: 720px) {
            [data-testid="stMainBlockContainer"] {
                padding-left: .85rem;
                padding-right: .85rem;
            }
            div[data-testid="stHorizontalBlock"] {
                flex-wrap: wrap !important;
                gap: .75rem !important;
            }
            div[data-testid="stHorizontalBlock"] > div[data-testid="column"] {
                flex: 1 1 100% !important;
                min-width: 100% !important;
            }
            .tm-step { min-height: auto; }
            .tm-hero { margin-left: 0; margin-right: 0; }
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
    uploaded_files: list,
    result: RankingResponse | None,
) -> None:
    """Show explicit workflow labels and text states at every viewport size."""
    if result is not None:
        current_step = 3
    elif uploaded_files:
        current_step = 2
    elif job_description.strip():
        current_step = 2
    else:
        current_step = 1
    steps = ("Define role", "Upload resumes", "Review evidence", "Export decisions")
    columns = st.columns(4, gap="small")
    for index, (column, label) in enumerate(zip(columns, steps, strict=True), start=1):
        state = "Complete" if index < current_step else (
            "Current step" if index == current_step else "Next step"
        )
        class_name = "tm-step tm-step-current" if index == current_step else "tm-step"
        column.markdown(
            f'<div class="{class_name}"><span class="tm-step-label">Step {index}: {label}</span>'
            f'<span class="tm-step-state">{state}</span></div>',
            unsafe_allow_html=True,
        )


def _render_job_skills(skills: list[str], error: str | None) -> None:
    """Render detected required skills as readable text and visual chips."""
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
        "Evidence bands are descriptive only: Strong evidence (70-100), "
        "Moderate evidence (40-69.99), Limited evidence (0-39.99). "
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
            "Final score": candidate.final_score,
            "Text similarity": candidate.text_similarity,
            "Skill coverage": candidate.skill_coverage,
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


def _render_methodology() -> None:
    """Make scoring, responsible use, and extraction limitations inspectable."""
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
        st.warning(RESPONSIBLE_USE_NOTICE)
        st.markdown("### Limitations")
        st.write(
            "Keyword and phrase matching can miss equivalent wording or context. "
            "PDF and DOCX layout extraction may not preserve every table, column, "
            "or visual cue. A missing skill means it was not detected, not that "
            "the candidate lacks it. This synthetic prototype is not validated "
            "for production hiring."
        )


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
      <p class="tm-description">Compare role-related evidence using transparent text similarity and skill coverage. Keep the final assessment with qualified human reviewers.</p>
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
    f'<div class="tm-responsible" role="note"><strong>Responsible use</strong>'
    f"<p>{html.escape(RESPONSIBLE_USE_NOTICE)}</p></div>",
    unsafe_allow_html=True,
)

if error := st.session_state.get("sample_job_error"):
    st.error(f"Sample job description unavailable: {error}")

st.markdown("## Review workflow")
current_result = st.session_state.get("ranking_result")
job_description = st.session_state["job_description"]
job_skills, job_skills_error = _detected_job_skills(job_description)
current_uploads = st.session_state.get("resume_uploads") or []
_render_progress(job_description, current_uploads, current_result)

role_column, skills_column = st.columns([1.45, 1], gap="large")
with role_column:
    with st.container(border=True):
        st.markdown("### 1. Define the role")
        job_description = st.text_area(
            "Job description",
            key="job_description",
            height=300,
            width="stretch",
            on_change=_invalidate_ranking,
            help=(
                "Describe role requirements only. Do not enter applicant names "
                "or other personal information."
            ),
        )
        st.caption("The description is used to identify job-related text and required skills.")
with skills_column:
    with st.container(border=True):
        st.markdown("### Detected required skills")
        _render_job_skills(job_skills, job_skills_error)

st.markdown("## Upload resumes")
with st.container(border=True):
    st.markdown("### 2. Add candidate documents")
    st.write(
        "PDF and DOCX only. Maximum 5 MB per file and 20 resumes per analysis. "
        "Documents are processed in memory and are not saved permanently."
    )
    uploaded_files = st.file_uploader(
        "Select PDF or DOCX resumes",
        type=["pdf", "docx"],
        accept_multiple_files=True,
        max_upload_size=5,
        width="stretch",
        key="resume_uploads",
        on_change=_invalidate_ranking,
        help="Upload one or more resumes; a generated candidate ID is used for scoring.",
    ) or []
    st.caption(f"{len(uploaded_files)} of {MAX_RESUMES_PER_REQUEST} resume slots selected.")

    acknowledged = st.checkbox(
        ACKNOWLEDGEMENT_LABEL,
        key="human_review_acknowledged",
        help="Required before the ranking pipeline can run.",
    )
    analyze_clicked = st.button(
        "Analyze resumes",
        type="primary",
        width="stretch",
        help="Parses the selected documents and runs the existing 70/30 scoring pipeline.",
    )
    if analyze_clicked:
        st.session_state["ranking_result"] = None
        st.session_state["ranking_error"] = None
        if not acknowledged:
            st.session_state["ranking_error"] = (
                "Acknowledge the human-review requirement before analysis."
            )
        elif not job_description.strip():
            st.session_state["ranking_error"] = "Enter a nonblank job description."
        elif not uploaded_files:
            st.session_state["ranking_error"] = "Upload at least one PDF or DOCX resume."
        elif len(uploaded_files) > MAX_RESUMES_PER_REQUEST:
            st.session_state["ranking_error"] = (
                f"Upload no more than {MAX_RESUMES_PER_REQUEST} resumes at a time."
            )
        else:
            validations = [
                validate_upload_metadata(upload.name, upload.size)
                for upload in uploaded_files
            ]
            invalid_file = next(
                (
                    (upload, validation)
                    for upload, validation in zip(
                        uploaded_files, validations, strict=True
                    )
                    if not validation.is_valid
                ),
                None,
            )
            if invalid_file is not None:
                upload, validation = invalid_file
                st.session_state["ranking_error"] = (
                    f"{upload.name}: {validation.message}"
                )
            else:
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
    if uploaded_files:
        validation_rows = []
        over_limit = len(uploaded_files) > MAX_RESUMES_PER_REQUEST
        for upload in uploaded_files:
            validation = validate_upload_metadata(upload.name, upload.size)
            if over_limit:
                status = f"Not ready - maximum {MAX_RESUMES_PER_REQUEST} files per request."
            elif isinstance(result, RankingResponse):
                status = "Analyzed - human review required."
            elif validation.is_valid:
                status = validation.message
            else:
                status = f"Not ready - {validation.message}"
            validation_rows.append(
                {
                    "Filename": upload.name,
                    "Size": f"{upload.size / (1024 * 1024):.2f} MB",
                    "Validation status": status,
                }
            )
        st.dataframe(
            validation_rows,
            hide_index=True,
            height=min(240, 80 + len(validation_rows) * 38),
            width="stretch",
            alt="Per-file resume validation status, filename, and size.",
        )
    else:
        st.caption("No documents selected yet.")

if not uploaded_files and not isinstance(
    st.session_state.get("ranking_result"), RankingResponse
):
    with st.container(border=True):
        st.markdown("### Your evidence workspace is ready")
        st.write(
            "Start by confirming the role requirements, then add PDF or DOCX "
            "resumes. The dashboard will show evidence and score components for "
            "human review without displaying full resume text."
        )

result = st.session_state.get("ranking_result")
if isinstance(result, RankingResponse):
    _render_ranking(result)
else:
    st.markdown("## Candidate evidence")
    st.info("Ranked evidence will appear here after you acknowledge human review and analyze resumes.")

_render_methodology()
