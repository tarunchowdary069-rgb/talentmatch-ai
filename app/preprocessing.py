"""Text normalization and exclusion of sensitive resume content."""

import html
import re
import unicodedata


class TextPreprocessingError(ValueError):
    """Raised when text input cannot be preprocessed."""


_SCRIPT_STYLE_PATTERN = re.compile(
    r"<(script|style)\b[^>]*>.*?</\1\s*>", re.IGNORECASE | re.DOTALL
)
_HTML_TAG_PATTERN = re.compile(r"<[^>]*>")
_EMAIL_PATTERN = re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b")
_URL_PATTERN = re.compile(r"\b(?:https?://|www\.)[^\s<]+", re.IGNORECASE)
_PHONE_PATTERN = re.compile(r"(?<!\w)\+?\d[\d().\-\s]{5,}\d(?!\w)")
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
_SKILL_ALIASES = {
    "powerbi": "power bi",
    "power-bi": "power bi",
    "sklearn": "scikit-learn",
    "scikit learn": "scikit-learn",
    "nlp": "natural language processing",
    "postgres": "postgresql",
    "nodejs": "node.js",
    "dotnet": ".net",
}


def _mask_url(match: re.Match[str]) -> str:
    """Mask a URL while retaining punctuation that follows it."""
    value = match.group(0)
    trailing = ""
    while value and value[-1] in ".,;:!?)]}":
        trailing = value[-1] + trailing
        value = value[:-1]
    return f"[url]{trailing}"


def _mask_phone(match: re.Match[str]) -> str:
    """Mask phone-like digit sequences without masking short numbers."""
    value = match.group(0)
    digits = re.sub(r"\D", "", value)
    if not 7 <= len(digits) <= 15:
        return value
    if re.fullmatch(r"\d{4}[-/]\d{2,4}", value.strip()):
        return value
    return "[phone]"


def _normalize_content(text: str) -> str:
    """Normalize text without validating whether its result is empty."""
    normalized = unicodedata.normalize("NFKC", text)
    normalized = html.unescape(normalized)
    normalized = _SCRIPT_STYLE_PATTERN.sub(" ", normalized)
    normalized = _HTML_TAG_PATTERN.sub(" ", normalized)
    normalized = _EMAIL_PATTERN.sub("[email]", normalized)
    normalized = _URL_PATTERN.sub(_mask_url, normalized)
    normalized = _PHONE_PATTERN.sub(_mask_phone, normalized)
    normalized = normalized.lower().replace("\r\n", "\n").replace("\r", "\n")
    normalized = re.sub(r"[^\S\n]+", " ", normalized)
    normalized = re.sub(r" *\n *", "\n", normalized)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def preprocess_text(text: str) -> str:
    """Normalize text, mask contact details, and preserve useful punctuation.

    Unicode is normalized using NFKC, ordinary text is lowercased, HTML
    markup is removed, and runs of whitespace are collapsed without removing
    technical tokens or section breaks.
    """
    if not isinstance(text, str):
        raise TextPreprocessingError("Text must be a string.")
    if not text.strip():
        raise TextPreprocessingError("Text must not be blank.")
    normalized = _normalize_content(text)
    if not normalized:
        raise TextPreprocessingError("Text must contain readable content.")
    return normalized


def normalize_skill_name(skill: str) -> str:
    """Return a lowercase canonical form for known skill aliases."""
    if not isinstance(skill, str):
        raise TextPreprocessingError("Skill name must be a string.")
    normalized = unicodedata.normalize("NFKC", skill)
    normalized = re.sub(r"\s+", " ", normalized).strip().casefold()
    if not normalized:
        raise TextPreprocessingError("Skill name must not be blank.")
    return _SKILL_ALIASES.get(normalized, normalized)


def normalize_text(text: str) -> str:
    """Backward-compatible text normalizer used by existing callers."""
    if not isinstance(text, str):
        raise TextPreprocessingError("Text must be a string.")
    return _normalize_content(text)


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
    return _normalize_content("\n".join(lines))


def sanitize_job_description(text: str) -> str:
    """Remove contact details and explicitly labeled sensitive fields."""
    return _normalize_content("\n".join(_remove_sensitive_lines(text)))
