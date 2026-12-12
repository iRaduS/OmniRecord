import pytest

from analyzer.ingestion.scrapers.audience.counting import count_groups, count_people
from analyzer.ingestion.scrapers.audience.fan_types import FanTypes
from analyzer.ingestion.scrapers.audience.schema import FoundType, NoTypeReason, PersonReview

TYPES = {"a1": "a", "a2": "a", "a3": "a", "a4": "a", "b1": "b", "likes": "plain", "angry": "bad"}
ROLES = {
    "a": "audience",
    "b": "audience",
    "empty": "audience",
    "plain": "neutral",
    "bad": "warning",
}
FAN_TYPES = FanTypes.model_validate(
    {
        "version": 1,
        "groups": {
            group: {"name": group, "role": role, "definition": ""} for group, role in ROLES.items()
        },
        "types": [
            {"id": id, "name": id, "group": group, "definition": ""} for id, group in TYPES.items()
        ],
    }
)


def person(name: str, *types: str, reason: NoTypeReason | None = None) -> PersonReview:
    found = [FoundType(type=t, comment_id=f"{name}-{t}") for t in types]
    return PersonReview(person=name, types=found, no_type_reason=reason)


def shares(*reviews: PersonReview) -> dict[str, float]:
    return {g.group: g.share for g in count_groups(reviews, FAN_TYPES, "audience")}


def test_each_person_is_one_vote() -> None:
    assert shares(person("1", "a1"), person("2", "a1", "b1")) == {"a": 0.75, "b": 0.25, "empty": 0}
    assert shares(person("1", "a1", "a2", "b1"))["a"] == pytest.approx(2 / 3, abs=0.001)


def test_only_audience_types_have_a_vote() -> None:
    assert shares(person("1", "a1", "likes", "angry"), person("2", "b1")) == {
        "a": 0.5,
        "b": 0.5,
        "empty": 0,
    }
    assert shares(person("1", "likes"), person("2", "angry")) == {"a": 0, "b": 0, "empty": 0}


def test_everybody_is_counted_exactly_once() -> None:
    reviews = [
        person("1", "a1", "angry"),  # critical, but here for a reason
        person("2", "likes"),
        person("3", "likes", "angry"),
        person("4", reason="too_little"),
        person("5", reason="other_artist"),
    ]
    people = count_people(reviews, FAN_TYPES, people_read=7)
    assert people.model_dump() == {
        "read": 7,
        "audience": 1,
        "just_like_the_song": 1,
        "critics": 1,
        "unclear": 2,
        "not_reviewed": 2,
    }


def test_main_types_are_the_three_biggest() -> None:
    reviews = [
        person("1", "a4"),
        person("2", "a4"),
        person("3", "a2"),
        person("4", "a1"),
        person("5", "a3"),
    ]
    group = count_groups(reviews, FAN_TYPES, "audience")[0]
    assert group.main_types == ["a4", "a1", "a2"]


def test_proof_is_the_most_liked_comments() -> None:
    reviews = [person(str(n), "a1") for n in range(12)]
    group = count_groups(reviews, FAN_TYPES, "audience")[0]
    proof = group.most_liked({"7-a1": 50, "3-a1": 9})
    assert proof[:2] == ["7-a1", "3-a1"]
    assert (len(group.proofs), len(proof)) == (12, 10)


def platform_shares(people: dict[str, list[PersonReview]]) -> dict[str, tuple[float, dict]]:
    reviews = [review for answers in people.values() for review in answers]
    where = {review.person: name for name, answers in people.items() for review in answers}
    groups = count_groups(reviews, FAN_TYPES, "audience", where)
    return {g.group: (g.share, g.platforms) for g in groups}


def test_platforms_count_the_same_whatever_their_size() -> None:
    big = [person(f"y{n}", "a1") for n in range(1000)]
    small = [person(f"t{n}", "b1") for n in range(100)]
    found = platform_shares({"youtube": big, "tiktok": small})
    assert found["a"] == (0.5, {"youtube": 1, "tiktok": 0})
    assert found["b"] == (0.5, {"youtube": 0, "tiktok": 1})


def test_a_platform_with_few_voters_counts_for_less() -> None:
    big = [person(f"y{n}", "a1") for n in range(1000)]
    few = [person(f"t{n}", "b1") for n in range(25)]
    assert platform_shares({"youtube": big, "tiktok": few})["b"][0] == 0.2  # 25 against 100
