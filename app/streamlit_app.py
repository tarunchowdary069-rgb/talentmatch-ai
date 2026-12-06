"""Streamlit interface for submitting resumes to the ranking API."""

import os

import requests
import streamlit as st

API_URL = os.environ.get("TALENTMATCH_API_URL", "http://localhost:8000")
MAX_UPLOAD_BYTES = 5 * 1024 * 1024

st.set_page_config(page_title="TalentMatch AI", page_icon="📄", layout="wide")
st.title("TalentMatch AI")
st.caption("Explainable resume screening and candidate ranking")
st.warning(
    "Decision support only. A qualified human must review every result. "
    "This system must not make automatic hiring decisions."
)

job_description = st.text_area("Job description", height=220)
resume_files = st.file_uploader(
    "Upload resumes (PDF or DOCX, up to 5 MB each)",
    type=["pdf", "docx"],
    accept_multiple_files=True,
)

if st.button("Rank candidates", type="primary"):
    if not job_description.strip() or not resume_files:
        st.error("Enter a job description and upload at least one resume.")
    elif any(upload.size > MAX_UPLOAD_BYTES for upload in resume_files):
        st.error("Each resume must be no larger than 5 MB.")
    else:
        files = [
            (
                "resumes",
                (upload.name, upload.getvalue(), upload.type or "application/octet-stream"),
            )
            for upload in resume_files
        ]
        try:
            response = requests.post(
                f"{API_URL.rstrip('/')}/rank",
                data={"job_description": job_description},
                files=files,
                timeout=60,
            )
            response.raise_for_status()
            payload = response.json()
        except requests.RequestException as error:
            st.error(f"Could not get ranking results from the API: {error}")
        else:
            st.info(payload["notice"])
            st.dataframe(payload["candidates"], use_container_width=True, hide_index=True)
