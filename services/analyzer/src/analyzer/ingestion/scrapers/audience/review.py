"""Asks the AI about every person, in groups, and checks what comes back."""

import json
import logging
import math
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Event
from typing import Any, get_args

from pydantic import BaseModel, ValidationError

from analyzer.ingestion.scrapers.audience.backends import Answer, Backend, BackendError
from analyzer.ingestion.scrapers.audience.fan_types import FanTypes, load_instructions
from analyzer.ingestion.scrapers.audience.schema import (
    Evidence,
    Fan,
    FoundType,
    NoTypeReason,
    PersonReview,
    Reviews,
)

log = logging.getLogger(__name__)

MAX_TYPES = 3
# A person the AI skipped gets a second chance; after that they count as not reviewed.
ROUNDS = 2
MAX_FAILURES_IN_A_ROW = 3


class _Found(BaseModel):
    type: str
    comment: int


class _Entry(BaseModel):
    person: int
    types: list[_Found]
    no_type_reason: NoTypeReason | None


class _Reply(BaseModel):
    people: list[_Entry]


def review_people(
    evidence: Evidence,
    people: Sequence[Fan],
    reviews: Reviews,
    backend: Backend,
    fan_types: FanTypes,
    *,
    people_per_call: int,
    calls_at_once: int,
    time_limit_s: float = math.inf,
    save: Callable[[Reviews], None] = lambda reviews: None,
) -> None:
    """Add a review to `reviews` for everyone who has none yet.

    `save` is called after every answer, so a run that stops halfway can continue where it was.
    Raises BackendError when the AI can't be used at all, for example with a wrong key.
    """
    instructions = build_instructions(evidence.artist_name, fan_types)
    schema = answer_schema(fan_types)
    titles = {post.id: post.title for post in evidence.posts}
    stop = Event()
    fatal: BackendError | None = None
    give_up_at = time.monotonic() + time_limit_s

    def ask(group: Sequence[Fan]) -> Answer | None:
        if time.monotonic() > give_up_at:
            stop.set()
        if stop.is_set():
            return None
        try:
            return backend.ask(instructions, describe(group, titles), schema)
        except BackendError as exc:
            if exc.fatal:  # here and not below, so that calls already in line don't go out
                stop.set()
            raise

    for _ in range(ROUNDS):
        known = {review.person for review in reviews.people}
        waiting = [fan for fan in people if fan.key not in known]
        groups = [waiting[i : i + people_per_call] for i in range(0, len(waiting), people_per_call)]
        failures = 0
        with ThreadPoolExecutor(max_workers=calls_at_once) as pool:
            calls = {pool.submit(ask, group): group for group in groups}
            for done, call in enumerate(as_completed(calls), start=1):
                try:
                    answer = call.result()
                    if answer is None:
                        continue
                    reviews.people += read_answer(answer.content, calls[call], fan_types)
                except (BackendError, ValidationError) as exc:
                    failures += 1
                    if isinstance(exc, BackendError) and exc.fatal:
                        fatal = exc
                    log.warning(
                        "call failed: %s",
                        exc if isinstance(exc, BackendError) else "unusable answer",
                    )
                    if failures == MAX_FAILURES_IN_A_ROW:
                        stop.set()
                    continue
                failures = 0
                reviews.usage.calls += 1
                reviews.usage.input_tokens += answer.input_tokens
                reviews.usage.output_tokens += answer.output_tokens
                save(reviews)
                log.info(
                    "%d of %d calls done, %d people reviewed",
                    done,
                    len(groups),
                    len(reviews.people),
                )
        if fatal:
            raise fatal
        if stop.is_set():
            log.error("stopped early: %d people reviewed", len(reviews.people))
            return


def build_instructions(artist_name: str, fan_types: FanTypes) -> str:
    types = "\n".join(f"- {t.id}: {t.definition}" for t in fan_types.types)
    return load_instructions("review.md").replace("{artist}", artist_name).replace("{types}", types)


def describe(group: Sequence[Fan], titles: dict[str, str]) -> str:
    """The people as JSON. Numbers instead of ids, so nothing points to an account."""
    people = [
        {
            "person": number,
            "comments": [
                {"comment": n, "video": titles.get(comment.post_id, ""), "text": comment.text}
                for n, comment in enumerate(fan.comments, start=1)
            ],
        }
        for number, fan in enumerate(group, start=1)
    ]
    return json.dumps(people, ensure_ascii=False)


def record(**properties: dict[str, Any]) -> dict[str, Any]:
    """A JSON Schema object where every field is required and nothing else is allowed."""
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def answer_schema(fan_types: FanTypes) -> dict[str, Any]:
    found = record(
        type={"type": "string", "enum": [t.id for t in fan_types.types]},
        comment={"type": "integer"},
    )
    reason = {"anyOf": [{"type": "string", "enum": list(get_args(NoTypeReason))}, {"type": "null"}]}
    person = record(
        person={"type": "integer"}, types={"type": "array", "items": found}, no_type_reason=reason
    )
    return record(people={"type": "array", "items": person})


def read_answer(
    content: dict[str, Any], group: Sequence[Fan], fan_types: FanTypes
) -> list[PersonReview]:
    """Keep only what holds up: real people, known types, and a comment that exists as proof."""
    known_types = fan_types.by_id
    reviews: dict[str, PersonReview] = {}
    for entry in _Reply.model_validate(content).people:
        if not 1 <= entry.person <= len(group) or group[entry.person - 1].key in reviews:
            continue
        fan = group[entry.person - 1]
        types: dict[str, FoundType] = {}
        for found in entry.types:
            has_proof = 1 <= found.comment <= len(fan.comments)
            if found.type in known_types and has_proof and len(types) < MAX_TYPES:
                comment_id = fan.comments[found.comment - 1].id
                types.setdefault(found.type, FoundType(type=found.type, comment_id=comment_id))
        reason = None if types else entry.no_type_reason
        if types or reason:
            reviews[fan.key] = PersonReview(
                person=fan.key, types=list(types.values()), no_type_reason=reason
            )
    return list(reviews.values())
