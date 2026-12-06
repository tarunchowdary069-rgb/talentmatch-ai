"""Explainable skill extraction using spaCy's PhraseMatcher."""

import json
from pathlib import Path
from typing import Any

import spacy
from spacy.matcher import PhraseMatcher

DEFAULT_TAXONOMY_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "skills_taxonomy.json"
)


class SkillExtractionError(ValueError):
    """Raised when a skill taxonomy cannot be loaded or validated."""


def load_taxonomy(path: Path = DEFAULT_TAXONOMY_PATH) -> list[dict[str, Any]]:
    """Load and validate canonical skill names and their aliases."""
    try:
        raw_taxonomy = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise SkillExtractionError(f"Could not load skills taxonomy: {path}") from error
    if not isinstance(raw_taxonomy, list):
        raise SkillExtractionError("The skills taxonomy must be a JSON list.")

    taxonomy: list[dict[str, Any]] = []
    for entry in raw_taxonomy:
        if (
            not isinstance(entry, dict)
            or not isinstance(entry.get("name"), str)
            or not entry["name"].strip()
            or not isinstance(entry.get("aliases", []), list)
            or not all(isinstance(alias, str) for alias in entry.get("aliases", []))
        ):
            raise SkillExtractionError("Each taxonomy entry needs a name and string aliases.")
        taxonomy.append(
            {
                "name": entry["name"].strip(),
                "aliases": [alias.strip() for alias in entry.get("aliases", []) if alias.strip()],
            }
        )
    return taxonomy


def extract_skills(
    text: str, taxonomy: list[dict[str, Any]] | None = None
) -> list[str]:
    """Return sorted canonical skills matched explicitly in the input text."""
    entries = taxonomy if taxonomy is not None else load_taxonomy()
    nlp = spacy.blank("en")
    matcher = PhraseMatcher(nlp.vocab, attr="LOWER")
    canonical_by_key: dict[str, str] = {}
    patterns = []
    for entry in entries:
        name = entry["name"]
        for phrase in [name, *entry.get("aliases", [])]:
            if phrase:
                patterns.append(nlp.make_doc(phrase))
                canonical_by_key[phrase.casefold()] = name
    if not patterns:
        return []

    matcher.add("SKILL", patterns)
    document = nlp.make_doc(text)
    matched = {
        canonical_by_key[document[start:end].text.casefold()]
        for _, start, end in matcher(document)
        if document[start:end].text.casefold() in canonical_by_key
    }
    return sorted(matched, key=str.casefold)
