"""Checks that persona cards describe segments, not people (docs/contracts/ingestion.md §5).

Catches what a machine can: @mentions, emails and links in card text. It cannot spot
a fan's real name, so the scrapers must never copy names or quotes into cards in the first place.
Problems are reported by field path only, never with the offending text.
"""

import re
from collections.abc import Iterable, Iterator

from analyzer.ingestion.models import PersonaSet

_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("an email address", re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")),
    ("an @mention", re.compile(r"(?<![\w@])@([A-Za-z0-9_.]{2,30})")),
    ("a link", re.compile(r"https?://|www\.", re.IGNORECASE)),
)

# Card fields with free text. topContent URLs in the fan-base facts point at the artist's own
# posts and are allowed.
_TEXT_FIELDS = (
    "name",
    "tagline",
    "humor",
    "aesthetic",
    "values",
    "hooks_that_work",
    "scroll_away_triggers",
    "share_triggers",
    "voice_samples",
    "follows_artist_for",
    "favorite_songs",
    "evidence",
)


def _texts(value: object, path: str) -> Iterator[tuple[str, str]]:
    if isinstance(value, str):
        yield path, value
    elif isinstance(value, list):
        for i, item in enumerate(value):
            yield from _texts(item, f"{path}[{i}]")


def identifies(text: str) -> bool:
    """Does the text hold an email address, an @mention or a link? Pure."""
    return any(pattern.search(text) for _, pattern in _PATTERNS)


def find_problems(persona_set: PersonaSet, allowed_handles: Iterable[str] = ()) -> list[str]:
    """Field paths that look like they identify a person. Empty when the set is clean. Pure."""
    allowed = {h.lstrip("@").lower() for h in allowed_handles if h}
    problems: list[str] = []
    for index, card in enumerate(persona_set.personas):
        for field in _TEXT_FIELDS:
            for path, text in _texts(getattr(card, field), f"personas[{index}].{field}"):
                for label, pattern in _PATTERNS:
                    matches = pattern.findall(text)
                    if label == "an @mention":
                        matches = [m for m in matches if m.lower() not in allowed]
                    if matches:
                        problems.append(f"{path} contains {label}")
    if persona_set.fanbase.notes:
        for label, pattern in _PATTERNS:
            if pattern.search(persona_set.fanbase.notes):
                problems.append(f"fanbase.notes contains {label}")
    return problems
