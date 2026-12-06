"""Text normalization and exclusion of sensitive resume content."""

import re
import unicodedata

_EMAIL_PATTERN = re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b")
_PHONE_PATTERN = re.compile(r"(?<!\w)(?:\+?\d[\d().\-\s]{7,}\d)(?!\w)")
_SECTION_PATTERN = re.compile(
    r"^\s*(?:professional\s+)?(?:summary|objective|experience|employment|"
    r"education|skills|projects|certifications|profile)\s*:?\s*$",
    re.IGNORECASE,
)
_SENSITIVE_LABEL_PATTERN = re.compile(
    r"^\s*(?:name|date\s+of\s+birth|dob|age|gender|sex|pronouns?|race|ethnicity|"
    r"religion|marital\s+status|disability|photograph|photo|address|"
    r"nationality|citizenship)\s*:",
    re.IGNORECASE,
)


def normalize_text(text: str) -> str:
    """Normalize Unicode and whitespace without changing meaningful wording."""
    normalized = unicodedata.normalize("NFKC", text)
    normalized = _EMAIL_PATTERN.sub(" ", normalized)
    normalized = _PHONE_PATTERN.sub(" ", normalized)
    return re.sub(r"\s+", " ", normalized).strip()


def _remove_sensitive_lines(text: str) -> list[str]:
    return [
        line.strip()
        for line in text.splitlines()
        if line.strip() and not _SENSITIVE_LABEL_PATTERN.match(line)
    ]


def sanitize_resume_text(text: str) -> str:
    """Prepare resume text for matching while omitting its identity header.

    The leading block before a recognizable resume section is excluded because
    it commonly contains candidate names and contact details. If no section
    heading exists, the first non-empty line is excluded.
    """
    lines = _remove_sensitive_lines(text)
    first_section = next(
        (index for index, line in enumerate(lines) if _SECTION_PATTERN.match(line)),
        None,
    )
    if first_section is not None:
        lines = lines[first_section:]
    else:
        lines = lines[1:]
    return normalize_text("\n".join(lines))


def sanitize_job_description(text: str) -> str:
    """Remove contact details and explicitly labeled sensitive fields."""
    return normalize_text("\n".join(_remove_sensitive_lines(text)))
