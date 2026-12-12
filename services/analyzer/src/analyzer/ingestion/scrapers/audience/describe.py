"""Asks the AI to describe the groups once they are counted: one call for the whole audience."""

import hashlib
import json
import logging
import random
import re
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import ValidationError

from analyzer.ingestion import privacy
from analyzer.ingestion.scrapers.audience.backends import Backend, BackendError
from analyzer.ingestion.scrapers.audience.counting import CountedGroup
from analyzer.ingestion.scrapers.audience.fan_types import FanTypes, load_instructions
from analyzer.ingestion.scrapers.audience.review import record
from analyzer.ingestion.scrapers.audience.schema import Description, Reviews

log = logging.getLogger(__name__)

COMMENTS_PER_GROUP = 40
ATTEMPTS = 3


def describe_audience(
    reviews: Reviews,
    audience: Sequence[CountedGroup],
    critics: Sequence[CountedGroup],
    texts: Mapping[str, str],
    backend: Backend,
    fan_types: FanTypes,
    language: str,
) -> None:
    """Fill in `reviews.description`. It stays empty when the AI gives no usable answer.

    A saved description is kept as long as it describes the same people, so nothing is asked twice.
    Raises BackendError when the AI can't be used at all.
    """
    present = [group for group in audience if group.proofs]
    if not present:
        reviews.description = None
        return
    data = describe_request(reviews.artist_name, present, critics, texts, fan_types, language)
    fingerprint = hashlib.sha256(data.encode()).hexdigest()[:16]
    if reviews.description and reviews.description_of == fingerprint:
        return

    reviews.description = None
    for _ in range(ATTEMPTS):
        try:
            answer = backend.ask(
                load_instructions("describe.md"), data, description_schema(present)
            )
            description = read_description(answer.content, present, list(texts.values()))
        except (BackendError, ValidationError) as exc:
            log.warning(
                "no description: %s", exc if isinstance(exc, BackendError) else "unusable answer"
            )
            if isinstance(exc, BackendError) and exc.fatal:
                raise
            continue
        reviews.description, reviews.description_of = description, fingerprint
        reviews.usage.calls += 1
        reviews.usage.input_tokens += answer.input_tokens
        reviews.usage.output_tokens += answer.output_tokens
        return


def describe_request(
    artist_name: str,
    audience: Sequence[CountedGroup],
    critics: Sequence[CountedGroup],
    texts: Mapping[str, str],
    fan_types: FanTypes,
    language: str,
) -> str:
    def sample(groups: Sequence[CountedGroup]) -> list[str]:
        # Random rather than most liked: likes show what is popular, not what the group is like.
        comments = sorted({comment for group in groups for comment in group.proofs.values()})
        chosen = random.Random(0).sample(comments, min(COMMENTS_PER_GROUP, len(comments)))
        return [texts[comment] for comment in chosen]

    groups = [
        {
            "group": group.group,
            "definition": fan_types.groups[group.group].definition,
            "share": group.share,
            "main_types": [fan_types.by_id[type_id].definition for type_id in group.main_types],
            "comments": sample([group]),
        }
        for group in audience
    ]
    request = {
        "artist": artist_name,
        "language": language,
        "groups": groups,
        "critics": sample(critics),
    }
    return json.dumps(request, ensure_ascii=False)


def description_schema(audience: Sequence[CountedGroup]) -> dict[str, Any]:
    text = {"type": "string"}
    lines = {"type": "array", "items": text}
    group = record(
        group={"type": "string", "enum": [group.group for group in audience]},
        who=text,
        sounds_like=lines,
        wants=lines,
        leaves_when=lines,
        shares_when=lines,
    )
    return record(summary=text, groups={"type": "array", "items": group}, criticism=lines)


def read_description(
    content: dict[str, Any], audience: Sequence[CountedGroup], texts: Sequence[str]
) -> Description:
    """Every group has to be there, and nothing may be somebody's real comment or point to them."""
    description = Description.model_validate(content)
    if sorted(g.group for g in description.groups) != sorted(g.group for g in audience):
        raise BackendError("the description doesn't cover every group once")
    real = {_plain(text) for text in texts}

    def is_safe(line: str) -> bool:
        return bool(line.strip()) and not is_copied(line, real) and not privacy.identifies(line)

    description.criticism = [line for line in description.criticism if is_safe(line)]
    if not is_safe(description.summary):
        raise BackendError("the summary can't be used")
    for group in description.groups:
        group.sounds_like = [line for line in group.sounds_like if is_safe(line)]
        group.wants = [line for line in group.wants if is_safe(line)]
        group.leaves_when = [line for line in group.leaves_when if is_safe(line)]
        group.shares_when = [line for line in group.shares_when if is_safe(line)]
        lists = (group.sounds_like, group.wants, group.leaves_when, group.shares_when)
        if not is_safe(group.who) or not all(lists):
            raise BackendError(f"the description of {group.group} is incomplete")
    return description


def is_copied(line: str, real_comments: set[str]) -> bool:
    """The same words as a real comment, or one inside the other. Up to three words is chance."""

    def overlaps(one: str, other: str) -> bool:
        short, long = sorted((one, other), key=len)
        return len(short.split()) > 3 and short in long

    plain = _plain(line)
    return any(plain == comment or overlaps(plain, comment) for comment in real_comments)


def _plain(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.lower()))
