# TalentMatch AI

TalentMatch AI is an explainable resume-screening prototype that compares resume text with a job description and surfaces evidence for human review. It is decision support only: it must not make automatic hiring decisions.

## Objective

Provide a transparent, reproducible way to prioritize resumes against job-related text and explicitly required skills. Candidate records use generated IDs; candidate names are not part of ranking inputs or outputs.

## Architecture

- **Streamlit frontend** accepts a job description and PDF/DOCX resume files, then displays ranked IDs and matching evidence.
- **FastAPI backend** validates uploads, extracts document text, filters identity-header and explicitly labeled sensitive content, extracts skills, and returns ranked results.
- **Parsing and preprocessing** use PyMuPDF for PDF and python-docx for DOCX; uploads are limited to 5 MB each.
- **Skill extraction** uses spaCy `PhraseMatcher` with the editable `data/skills_taxonomy.json` taxonomy.
- **Ranking** combines scikit-learn TF-IDF cosine similarity and required-skill coverage. `tests/` contains focused unit and API tests.

## Technology stack

- Python 3.12
- FastAPI and Uvicorn
- Streamlit
- scikit-learn
- PyMuPDF and python-docx
- spaCy

## Setup

From the repository root, create and activate a Python 3.12 virtual environment, then install the direct dependencies:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Start the API and frontend in separate terminals:

```powershell
uvicorn app.api:app --reload
```

```powershell
streamlit run app/streamlit_app.py
```

The frontend uses `http://localhost:8000` by default. Set `TALENTMATCH_API_URL` to use another API address. Run tests with `python -m pytest`.

## Scoring formula

For each resume, TF-IDF is calculated over canonical skills explicitly detected using the configured taxonomy. Other resume text—including names and non-skill content—does not enter either score component.

For each resume:

```text
final score = 100 × (0.70 × TF-IDF cosine similarity
                     + 0.30 × required-skill coverage)
```

TF-IDF cosine similarity measures overlap among taxonomy-recognized skills. Required-skill coverage is the fraction of skills explicitly found in the job description that are also found in the resume. Both components are in `[0, 1]`; the weighted score is therefore in `[0, 100]`. Results include matched and missing required skills as evidence. Scores are not calibrated probabilities and should not be interpreted as such.

## Responsible-AI notice

**Human review is mandatory.** This tool is decision support only and must not make automatic hiring decisions. Review the underlying resume and job-related evidence before taking any action. Do not use the system to infer or score candidate name, age, gender, photograph, address, religion, marital status, race, ethnicity, disability, or other protected attributes. The application does not create candidate-name fields; scoring uses only taxonomy-recognized skills and generated candidate IDs. Resume identity headers and explicitly labeled sensitive fields are also excluded during preprocessing. Text filtering is imperfect and is not a guarantee that all sensitive information has been removed. Configure lawful, job-related criteria and maintain appropriate oversight.

## Limitations

- Phrase-based extraction recognizes only the skills and aliases present in the taxonomy; it can miss equivalent wording and context.
- TF-IDF captures overlap among recognized skill phrases, not full meaning, qualifications, or job performance; the taxonomy can omit relevant skills.
- Resume layouts and scanned/image-only PDFs may yield incomplete or empty extracted text; OCR is not included.
- Header and labeled-field filtering is heuristic. It cannot guarantee removal of all identifying or protected information, so human safeguards remain necessary.
- Ranking quality and fairness require validation on representative, appropriately governed data before any real-world use. Synthetic samples are not evidence of validity.
- The prototype does not authenticate users, persist results, or provide deployment configuration.
