"""Turns reviews into numbers. Pure functions, no AI."""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from analyzer.ingestion.scrapers.audience.fan_types import FanTypes
from analyzer.ingestion.scrapers.audience.schema import People, PersonReview, Role

MAX_MAIN_TYPES = 3
MAX_PROOFS = 10
# From this many votes on, a platform counts as much as any other.
FULL_WEIGHT_VOTES = 100


@dataclass
class CountedGroup:
    group: str
    share: float = 0
    platforms: dict[str, float] = field(default_factory=dict)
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
    reviews: Sequence[PersonReview],
    fan_types: FanTypes,
    role: Role,
    platform_of: Mapping[str, str] | None = None,
) -> list[CountedGroup]:
    """Every group with this role, also the empty ones, biggest first.

    Each person is one vote, split evenly between their types with this role, so the shares add up
    to 1. `platform_of` says where each person wrote. Platforms count the same, so the one with the
    most comments doesn't decide the result; one with only a few voters counts for less.
    """
    groups = {group_id: CountedGroup(group_id) for group_id in fan_types.group_ids(role)}
    votes: dict[str, Counter[str]] = {}
    for review in reviews:
        types = [found for found in review.types if fan_types.role(found.type) == role]
        platform = (platform_of or {}).get(review.person, "")
        for found in types:
            group = groups[fan_types.by_id[found.type].group]
            votes.setdefault(platform, Counter())[group.group] += 1 / len(types)
            group.types[found.type] += 1
            group.proofs.setdefault(review.person, found.comment_id)

    weights = {name: min(counter.total(), FULL_WEIGHT_VOTES) for name, counter in votes.items()}
    for group in groups.values():
        shares = {name: votes[name][group.group] / votes[name].total() for name in votes}
        group.platforms = {name: round(share, 3) for name, share in shares.items()}
        total = sum(weights.values())
        exact = sum(weights[name] * share for name, share in shares.items()) / total if total else 0
        group.share = round(exact, 3)
    return sorted(groups.values(), key=lambda g: (-g.share, g.group))
