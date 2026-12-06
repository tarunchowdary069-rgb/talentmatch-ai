"""Accessible Streamlit interface for in-process, explainable resume ranking."""

import streamlit as st

from app.parsers import MAX_RESUME_SIZE_BYTES
from app.schemas import RankingResponse
from app.streamlit_service import (
    MAX_RESUMES_PER_REQUEST,
    ResumeUpload,
    StreamlitServiceError,
    load_sample_job_description,
    rank_uploaded_resumes,
    ranking_to_csv,
)

RESPONSIBLE_USE_NOTICE = (
    "Decision-support prototype only. Rankings require meaningful human review "
    "and must not be used as automatic hiring decisions."
)

st.set_page_config(page_title="TalentMatch AI", layout="wide")
st.title("TalentMatch AI")
st.warning(RESPONSIBLE_USE_NOTICE, title="Responsible use")
st.caption(
    "Compare job-related resume evidence using explainable text similarity and "
    "required-skill coverage. Candidate rankings are not hiring decisions."
)

if "ranking_result" not in st.session_state:
    st.session_state["ranking_result"] = None

try:
    sample_job_description = load_sample_job_description()
except StreamlitServiceError as error:
    sample_job_description = ""
    st.error(f"Sample job description unavailable: {error}")

with st.form("resume_ranking_form"):
    job_description = st.text_area(
        "Job description",
        value=sample_job_description,
        height=240,
        help="Describe role requirements. Do not include applicant personal information.",
    )
    uploaded_files = st.file_uploader(
        "Upload resumes (PDF or DOCX; maximum 5 MB each, up to 20 files)",
        type=["pdf", "docx"],
        accept_multiple_files=True,
        max_upload_size=5,
        help="Files are processed in memory and are not saved permanently.",
    )
    acknowledged = st.checkbox(
        "I understand this tool supports human review and does not make hiring decisions."
    )
    submitted = st.form_submit_button(
        "Rank candidates",
        type="primary",
        width="stretch",
    )

if submitted:
    st.session_state["ranking_result"] = None
    if not acknowledged:
        st.error("Confirm the human-review requirement before ranking.")
    elif len(uploaded_files) > MAX_RESUMES_PER_REQUEST:
        st.error(f"Upload no more than {MAX_RESUMES_PER_REQUEST} resumes at a time.")
    elif any(upload.size > MAX_RESUME_SIZE_BYTES for upload in uploaded_files):
        st.error("Each resume must be no larger than 5 MB.")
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
            st.error(f"Could not rank resumes: {error}")
        else:
            st.success("Ranking is ready for human review.")

result = st.session_state["ranking_result"]
if isinstance(result, RankingResponse):
    st.subheader("Detected job skills")
    if result.job_skills:
        st.write(", ".join(result.job_skills))
    else:
        st.info("No required skills were detected in the job description.")

    for warning in result.warnings:
        st.warning(warning)

    st.subheader("Ranked candidates")
    display_rows = [
        {
            "Rank": candidate.rank,
            "Candidate ID": candidate.candidate_id,
            "Filename": candidate.filename,
            "Final score": candidate.final_score,
            "Text similarity": candidate.text_similarity,
            "Skill coverage": candidate.skill_coverage,
            "Matched skills": ", ".join(candidate.matched_skills),
            "Missing skills": ", ".join(candidate.missing_skills),
            "Review required": candidate.review_required,
        }
        for candidate in result.ranking
    ]
    st.dataframe(
        display_rows,
        hide_index=True,
        width="stretch",
        alt="Ranked candidates with final score, text similarity, skill coverage, and review status.",
    )

    chart_rows = [
        {
            "Candidate ID": candidate.candidate_id,
            "Text similarity (%)": candidate.text_similarity,
            "Skill coverage (%)": candidate.skill_coverage,
        }
        for candidate in result.ranking
    ]
    st.subheader("Component scores")
    st.bar_chart(
        chart_rows,
        x="Candidate ID",
        y=["Text similarity (%)", "Skill coverage (%)"],
        horizontal=True,
        sort=False,
        width="stretch",
        alt="Comparison of text similarity and required-skill coverage scores by candidate ID.",
    )

    st.subheader("Candidate details")
    st.caption("Full resume text is not displayed.")
    for candidate in result.ranking:
        with st.expander(
            f"{candidate.candidate_id} - rank {candidate.rank}",
            key=f"candidate_details_{candidate.candidate_id}",
        ):
            st.write(f"Filename: {candidate.filename}")
            score_columns = st.columns(3)
            score_columns[0].metric("Final score", f"{candidate.final_score:.1f} / 100")
            score_columns[1].metric(
                "Text similarity", f"{candidate.text_similarity:.1f} / 100"
            )
            score_columns[2].metric(
                "Skill coverage", f"{candidate.skill_coverage:.1f} / 100"
            )
            st.write(
                "Matched skills:",
                ", ".join(candidate.matched_skills) or "None detected",
            )
            st.write(
                "Missing skills:",
                ", ".join(candidate.missing_skills) or "None",
            )
            st.write(
                "Candidate skills:",
                ", ".join(candidate.candidate_skills) or "None detected",
            )
            st.write(f"Review required: {'Yes' if candidate.review_required else 'No'}")

    st.subheader("Compare candidates")
    candidate_ids = [candidate.candidate_id for candidate in result.ranking]
    if len(candidate_ids) < 2:
        st.info("At least two candidates are needed for a comparison.")
    else:
        first_column, second_column = st.columns(2)
        first_id = first_column.selectbox(
            "First candidate ID",
            candidate_ids,
            index=0,
            key="comparison_first_candidate",
        )
        second_id = second_column.selectbox(
            "Second candidate ID",
            candidate_ids,
            index=1,
            key="comparison_second_candidate",
        )
        if first_id == second_id:
            st.info("Choose two different candidate IDs to compare.")
        else:
            candidates_by_id = {
                candidate.candidate_id: candidate for candidate in result.ranking
            }
            comparison_columns = st.columns(2)
            for column, candidate_id in zip(
                comparison_columns, (first_id, second_id), strict=True
            ):
                candidate = candidates_by_id[candidate_id]
                column.markdown(f"**{candidate.candidate_id}**")
                column.metric("Final score", f"{candidate.final_score:.1f} / 100")
                column.metric(
                    "Text similarity", f"{candidate.text_similarity:.1f} / 100"
                )
                column.metric(
                    "Skill coverage", f"{candidate.skill_coverage:.1f} / 100"
                )
                column.write(
                    f"Matched skills: {', '.join(candidate.matched_skills) or 'None detected'}"
                )
                column.write(
                    f"Missing skills: {', '.join(candidate.missing_skills) or 'None'}"
                )

    st.download_button(
        "Download ranking as CSV",
        data=ranking_to_csv(result),
        file_name="talentmatch-ranking.csv",
        mime="text/csv",
        width="stretch",
    )
