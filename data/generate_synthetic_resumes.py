"""Generate deterministic, artificial TalentMatch AI demonstration resumes."""

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from docx import Document
from docx.document import Document as DocumentType

DATA_DIRECTORY = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIRECTORY = DATA_DIRECTORY / "synthetic_resumes"
FIXED_TIMESTAMP = datetime(2024, 1, 1, tzinfo=timezone.utc)


@dataclass(frozen=True)
class ResumeProfile:
    """Content sections for one synthetic candidate profile."""

    candidate_id: str
    summary: str
    skills: str
    experience: tuple[str, ...]
    education: str
    projects: tuple[str, ...]
    certifications: tuple[str, ...]


PROFILES = (
    ResumeProfile(
        candidate_id="CAND-001",
        summary=(
            "BI analyst focused on turning operational data into reliable "
            "management reporting and clear performance insights."
        ),
        skills=(
            "SQL, Power BI, Tableau, Microsoft Excel, data visualization, "
            "statistics, Azure"
        ),
        experience=(
            "Built Power BI dashboards for service and sales teams, combining "
            "SQL extracts with Excel reconciliation checks.",
            "Partnered with stakeholders to define KPI rules and investigate "
            "data-quality issues before monthly reporting cycles.",
        ),
        education=(
            "Bachelor's degree in Information Systems, with coursework in "
            "statistics and relational database design."
        ),
        projects=(
            "Designed a service-performance dashboard with documented measures, "
            "trend views and a scheduled Azure data refresh.",
        ),
        certifications=(
            "Microsoft Certified: Power BI Data Analyst Associate",
        ),
    ),
    ResumeProfile(
        candidate_id="CAND-002",
        summary=(
            "Data analyst experienced in exploring business datasets, validating "
            "reporting inputs and presenting findings to non-technical teams."
        ),
        skills=(
            "SQL, Python, Microsoft Excel, Tableau, statistics, data "
            "visualization, PostgreSQL"
        ),
        experience=(
            "Used SQL and Python to combine sales and support records, check "
            "data quality and explain weekly movement in key measures.",
            "Maintained Excel and Tableau reporting for planning reviews and "
            "documented assumptions behind recurring analysis.",
        ),
        education=(
            "Bachelor's degree in Applied Analytics, including statistics and "
            "database fundamentals."
        ),
        projects=(
            "Analyzed product usage trends and presented a concise set of "
            "visualizations with recommendations for follow-up analysis.",
        ),
        certifications=(
            "Google Data Analytics Professional Certificate",
        ),
    ),
    ResumeProfile(
        candidate_id="CAND-003",
        summary=(
            "Business analyst who clarifies operational needs and helps teams "
            "turn agreed requirements into measurable process improvements."
        ),
        skills=(
            "Business analysis, requirements gathering, Microsoft Excel, "
            "SQL fundamentals, process mapping, stakeholder communication"
        ),
        experience=(
            "Facilitated requirements sessions, documented acceptance criteria "
            "and mapped current-state workflows for an operations team.",
            "Maintained Excel trackers for service measures and supported a BI "
            "analyst with definitions for a basic Power BI report.",
        ),
        education=(
            "Bachelor's degree in Business Information Technology."
        ),
        projects=(
            "Prepared a reporting requirements pack that aligned team measures "
            "and reduced conflicting interpretations of monthly totals.",
        ),
        certifications=(
            "Professional development in business analysis foundations",
        ),
    ),
    ResumeProfile(
        candidate_id="CAND-004",
        summary=(
            "Machine-learning specialist who builds and evaluates predictive "
            "models, with experience sharing model results with analytics teams."
        ),
        skills=(
            "Python, scikit-learn, machine learning, statistics, SQL, Azure"
        ),
        experience=(
            "Developed reproducible model experiments in Python and summarized "
            "evaluation results for product and data partners.",
            "Prepared SQL feature tables and worked with a BI analyst to show "
            "model outcomes in a Power BI review page.",
        ),
        education=(
            "Master's degree in Data Science, with emphasis on statistical "
            "learning and experimental evaluation."
        ),
        projects=(
            "Compared classification approaches using cross-validation and "
            "delivered a dashboard-ready table of model performance measures.",
        ),
        certifications=(
            "Microsoft Certified: Azure AI Fundamentals",
        ),
    ),
    ResumeProfile(
        candidate_id="CAND-005",
        summary=(
            "Web developer delivering accessible user interfaces and dependable "
            "service integrations for internal and customer-facing products."
        ),
        skills=(
            "TypeScript, React.js, Node.js, REST API, PostgreSQL, Git, Docker"
        ),
        experience=(
            "Implemented React.js workflows and Node.js endpoints backed by "
            "PostgreSQL, with automated tests and release documentation.",
            "Added event instrumentation to a product workflow and coordinated "
            "with analysts on a structured export for usage review.",
        ),
        education=(
            "Bachelor's degree in Software Engineering."
        ),
        projects=(
            "Created a responsive service portal with reusable components and "
            "containerized development tooling.",
        ),
        certifications=(
            "Professional development in web accessibility",
        ),
    ),
    ResumeProfile(
        candidate_id="CAND-006",
        summary=(
            "Project coordinator supporting delivery teams with clear plans, "
            "meeting records and timely progress communication."
        ),
        skills=(
            "Project management, Jira, communication, stakeholder coordination, "
            "Microsoft Excel, risk tracking"
        ),
        experience=(
            "Maintained project schedules, recorded decisions and followed up "
            "on delivery risks across a cross-functional program.",
            "Prepared weekly status summaries and basic Excel progress charts "
            "for project reviews.",
        ),
        education=(
            "Diploma in Project Administration and Operations."
        ),
        projects=(
            "Coordinated a phased process rollout, keeping action owners and "
            "milestones visible to participating teams.",
        ),
        certifications=(
            "Certified Associate in Project Management (CAPM)",
        ),
    ),
)


def _set_fixed_metadata(document: DocumentType, candidate_id: str) -> None:
    """Set stable, non-personal document metadata for reproducible output."""
    properties = document.core_properties
    properties.author = "TalentMatch AI Synthetic Dataset"
    properties.last_modified_by = "TalentMatch AI Synthetic Dataset"
    properties.title = f"Synthetic Resume {candidate_id}"
    properties.subject = "Artificial resume for software testing"
    properties.created = FIXED_TIMESTAMP
    properties.modified = FIXED_TIMESTAMP
    properties.revision = 1


def _write_profile(profile: ResumeProfile, output_directory: Path) -> Path:
    """Write one profile to a DOCX file without using temporary resume files."""
    document = Document()
    _set_fixed_metadata(document, profile.candidate_id)
    document.add_heading(profile.candidate_id, level=0)

    document.add_heading("Summary", level=1)
    document.add_paragraph(profile.summary)

    document.add_heading("Skills", level=1)
    document.add_paragraph(profile.skills)

    document.add_heading("Experience", level=1)
    for item in profile.experience:
        document.add_paragraph(item, style="List Bullet")

    document.add_heading("Education", level=1)
    document.add_paragraph(profile.education)

    document.add_heading("Projects", level=1)
    for item in profile.projects:
        document.add_paragraph(item, style="List Bullet")

    document.add_heading("Certifications", level=1)
    for item in profile.certifications:
        document.add_paragraph(item, style="List Bullet")

    output_path = output_directory / f"{profile.candidate_id}.docx"
    document.save(output_path)
    return output_path


def generate_resumes(
    output_directory: Path = DEFAULT_OUTPUT_DIRECTORY,
) -> list[Path]:
    """Generate the six deterministic synthetic resumes in ``output_directory``."""
    output_directory.mkdir(parents=True, exist_ok=True)
    return [_write_profile(profile, output_directory) for profile in PROFILES]


def main() -> None:
    """Generate the demonstration DOCX resumes from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIRECTORY,
        help="Directory to receive the generated DOCX files.",
    )
    arguments = parser.parse_args()
    generated = generate_resumes(arguments.output_dir)
    print(f"Generated {len(generated)} synthetic resumes in {arguments.output_dir}")


if __name__ == "__main__":
    main()
