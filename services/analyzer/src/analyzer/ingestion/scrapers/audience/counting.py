"""Turns reviews into numbers. Pure functions, no AI."""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from analyzer.ingestion.scrapers.audience.fan_types import FanTypes
from analyzer.ingestion.scrapers.audience.schema import People, PersonReview, Role

MAX_MAIN_TYPES = 3
MAX_PROOFS = 10


@dataclass
class CountedGroup:
    group: str
    votes: float = 0
    share: float = 0
    # The comment that shows each person belongs here, by person.
    proofs: dict[str, str] = field(default_factory=dict)
    types: Counter[str] = field(default_factory=Counter)

    @property
    def main_types(self) -> list[str]:
        ranked = sorted(self.types.items(), key=lambda pair: (-pair[1], pair[0]))
        return [type_id for type_id, _ in ranked[:MAX_MAIN_TYPES]]

    def most_liked(self, likes: Mapping[str, int]) -> list[str]:
        comments = sorted(set(self.proofs.values()), key=lambda c: (-likes.get(c, 0), c))
        return comments[:MAX_PROOFS]


def count_people(reviews: Sequence[PersonReview], fan_types: FanTypes, people_read: int) -> People:
    """Someone who criticizes but is also here for a reason is part of the audience."""
    counts: Counter[Role | None] = Counter()
    for review in reviews:
        roles = {fan_types.role(found.type) for found in review.types}
        order: tuple[Role, ...] = ("audience", "warning", "neutral")
        counts[next((role for role in order if role in roles), None)] += 1
    return People(
        read=people_read,
        audience=counts["audience"],
        just_like_the_song=counts["neutral"],
        critics=counts["warning"],
        unclear=counts[None],
        not_reviewed=people_read - len(reviews),
    )


def count_groups(
    reviews: Sequence[PersonReview], fan_types: FanTypes, role: Role
) -> list[CountedGroup]:
    """Every group with this role, also the empty ones, biggest first.

    Each person is one vote, split evenly between their types with this role, so the shares add up
    to 1.
    """
    groups = {group_id: CountedGroup(group_id) for group_id in fan_types.group_ids(role)}
    for review in reviews:
        types = [found for found in review.types if fan_types.role(found.type) == role]
        for found in types:
            group = groups[fan_types.by_id[found.type].group]
            group.votes += 1 / len(types)
            group.types[found.type] += 1
            group.proofs.setdefault(review.person, found.comment_id)

    total = sum(group.votes for group in groups.values())
    for group in groups.values():
        group.share = round(group.votes / total, 3) if total else 0
    return sorted(groups.values(), key=lambda g: (-g.votes, g.group))
