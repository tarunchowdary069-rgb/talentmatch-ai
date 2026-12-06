"""Explainable skill extraction using spaCy's PhraseMatcher."""

import json
import re
from pathlib import Path
from typing import Any

import spacy
from spacy.matcher import PhraseMatcher
from spacy.tokens import Span

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TAXONOMY_PATH = PROJECT_ROOT / "data" / "skills_taxonomy.json"
SKILL_CATEGORIES = (
    "programming",
    "databases",
    "analytics_and_bi",
    "machine_learning",
    "cloud_and_devops",
    "web_development",
    "business_analysis",
    "project_management",
    "communication",
)


class SkillExtractionError(ValueError):
    """Raised when skill text or taxonomy data is invalid."""


def _normalized_phrase(value: str) -> str:
    """Normalize capitalization and whitespace for taxonomy lookups."""
    return re.sub(r"\s+", " ", value).strip().casefold()


def _validate_taxonomy(
    raw_taxonomy: Any, *, allow_missing_category: bool = False
) -> list[dict[str, Any]]:
    """Validate taxonomy entries and return normalized dictionaries."""
    if not isinstance(raw_taxonomy, list):
        raise SkillExtractionError("The skills taxonomy must be a JSON list.")

    taxonomy: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    for entry in raw_taxonomy:
        if not isinstance(entry, dict):
            raise SkillExtractionError("Each taxonomy entry must be an object.")
        name = entry.get("name")
        aliases = entry.get("aliases", [])
        category = entry.get("category")
        if (
            not isinstance(name, str)
            or not name.strip()
            or not isinstance(aliases, list)
            or not all(isinstance(alias, str) for alias in aliases)
        ):
            raise SkillExtractionError(
                "Each taxonomy entry needs a name and a list of string aliases."
            )
        if category is None and allow_missing_category:
            category = "programming"
        if category not in SKILL_CATEGORIES:
            raise SkillExtractionError("Each taxonomy entry needs a valid category.")

        canonical_name = name.strip()
        name_key = _normalized_phrase(canonical_name)
        if name_key in seen_names:
            raise SkillExtractionError("Canonical skill names must be unique.")
        seen_names.add(name_key)
        taxonomy.append(
            {
                "name": canonical_name,
                "category": category,
                "aliases": [alias.strip() for alias in aliases if alias.strip()],
            }
        )
    return taxonomy


def load_taxonomy(path: Path = DEFAULT_TAXONOMY_PATH) -> list[dict[str, Any]]:
    """Load taxonomy JSON from the project root or an explicit file path."""
    resolved_path = path if path.is_absolute() else PROJECT_ROOT / path
    try:
        raw_taxonomy = json.loads(resolved_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        raise SkillExtractionError("Could not load the skills taxonomy file.") from None
    return _validate_taxonomy(raw_taxonomy)


class SkillExtractor:
    """Match taxonomy skills and aliases exactly using spaCy phrase patterns."""

    def __init__(
        self,
        taxonomy_path: Path | None = None,
        taxonomy: list[dict[str, Any]] | None = None,
    ) -> None:
        """Create an extractor from the project taxonomy or supplied entries."""
        if taxonomy_path is not None and taxonomy is not None:
            raise SkillExtractionError("Supply either taxonomy_path or taxonomy, not both.")
        self.taxonomy = (
            _validate_taxonomy(taxonomy, allow_missing_category=True)
            if taxonomy is not None
            else load_taxonomy(taxonomy_path or DEFAULT_TAXONOMY_PATH)
        )
        self._nlp = spacy.blank("en")
        self._matcher = PhraseMatcher(self._nlp.vocab, attr="LOWER")
        self._canonical_by_phrase: dict[tuple[str, ...], str] = {}
        self._canonical_by_name: dict[str, str] = {}
        patterns = []

        for entry in self.taxonomy:
            canonical = entry["name"]
            names = [canonical, *entry["aliases"]]
            for name in names:
                phrase = self._nlp.make_doc(name)
                if not phrase:
                    continue
                signature = tuple(token.text.casefold() for token in phrase)
                prior = self._canonical_by_phrase.get(signature)
                if prior is not None and prior != canonical:
                    raise SkillExtractionError(
                        "A taxonomy alias cannot refer to multiple skills."
                    )
                self._canonical_by_phrase[signature] = canonical
                self._canonical_by_name[_normalized_phrase(name)] = canonical
                patterns.append(phrase)
        if patterns:
            self._matcher.add("CANONICAL_SKILLS", patterns)

    def extract(self, text: str) -> list[str]:
        """Extract sorted, unique canonical skill names from nonblank text."""
        if not isinstance(text, str):
            raise SkillExtractionError("Skill input must be a string.")
        if not text.strip():
            raise SkillExtractionError("Skill input must not be blank.")

        document = self._nlp.make_doc(text)
        matches: set[str] = set()
        for _, start, end in self._matcher(document):
            span = document[start:end]
            signature = tuple(token.text.casefold() for token in span)
            canonical = self._canonical_by_phrase[signature]
            if self._is_partial_single_character_match(span, canonical, text):
                continue
            matches.add(canonical)
        return sorted(matches, key=str.casefold)

    @staticmethod
    def _is_partial_single_character_match(
        span: Span, canonical: str, text: str
    ) -> bool:
        """Avoid treating C or R inside punctuation-based tokens as standalone."""
        if canonical.casefold() not in {"c", "r"}:
            return False
        before = text[span.start_char - 1] if span.start_char else ""
        after = text[span.end_char] if span.end_char < len(text) else ""
        return (bool(before) and before in "+#&") or (
            bool(after) and after in "+#&"
        )

    def categorize(self, skills: list[str]) -> dict[str, list[str]]:
        """Group known canonical skills or aliases by taxonomy category."""
        if not isinstance(skills, list):
            raise SkillExtractionError("Skills must be supplied as a list.")
        categories = {category: set() for category in SKILL_CATEGORIES}
        category_by_name = {
            _normalized_phrase(entry["name"]): entry["category"]
            for entry in self.taxonomy
        }
        for entry in self.taxonomy:
            for alias in entry["aliases"]:
                category_by_name[_normalized_phrase(alias)] = entry["category"]

        for skill in skills:
            if not isinstance(skill, str) or not skill.strip():
                raise SkillExtractionError("Each skill must be a nonblank string.")
            key = _normalized_phrase(skill)
            category = category_by_name.get(key)
            if category is None:
                raise SkillExtractionError("A supplied skill is not in the taxonomy.")
            canonical = self._canonical_by_name[key]
            categories[category].add(canonical)

        return {
            category: sorted(names, key=str.casefold)
            for category, names in categories.items()
        }


_DEFAULT_EXTRACTOR: SkillExtractor | None = None


def _get_default_extractor() -> SkillExtractor:
    """Create and cache the extractor backed by the project taxonomy."""
    global _DEFAULT_EXTRACTOR
    if _DEFAULT_EXTRACTOR is None:
        _DEFAULT_EXTRACTOR = SkillExtractor()
    return _DEFAULT_EXTRACTOR


def extract_skills(
    text: str, taxonomy: list[dict[str, Any]] | None = None
) -> list[str]:
    """Extract canonical skills, optionally using an in-memory taxonomy."""
    extractor = SkillExtractor(taxonomy=taxonomy) if taxonomy is not None else _get_default_extractor()
    return extractor.extract(text)


def categorize_skills(skills: list[str]) -> dict[str, list[str]]:
    """Group canonical skills by the default taxonomy categories."""
    return _get_default_extractor().categorize(skills)
