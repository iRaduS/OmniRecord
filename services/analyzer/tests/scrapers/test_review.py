import json
import stat
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from analyzer.ingestion.errors import IngestionError
from analyzer.ingestion.scrapers.audience import __main__ as command
from analyzer.ingestion.scrapers.audience.backends import Answer, BackendError
from analyzer.ingestion.scrapers.audience.backends.claude import ClaudeBackend
from analyzer.ingestion.scrapers.audience.backends.codex import CodexBackend
from analyzer.ingestion.scrapers.audience.backends.openai import OpenAIBackend
from analyzer.ingestion.scrapers.audience.fan_types import load_fan_types
from analyzer.ingestion.scrapers.audience.review import (
    answer_schema,
    build_instructions,
    describe,
    read_answer,
)
from analyzer.ingestion.scrapers.audience.run import pick_people, profile
from analyzer.ingestion.scrapers.audience.schema import Evidence, Fan, Reviews
from analyzer.ingestion.scrapers.settings import load_settings
from tests.scrapers.conftest import make_settings

SETTINGS = make_settings(review_people_per_call=2, review_calls_at_once=2)
ONE_BY_ONE = make_settings(review_people_per_call=1, review_calls_at_once=1)


def make_evidence(people: int = 5) -> Evidence:
    return Evidence.model_validate(
        {
            "request_id": "r1",
            "artist_name": "Artist",
            "posts": [{"id": "p1", "title": "Song"}],
            "fans": [
                {
                    "author_hash": f"fan{n}",
                    "comments": [{"id": f"c{n}", "post_id": "p1", "text": f"text {n}", "likes": n}],
                }
                for n in range(people)
            ],
        }
    )


class FakeBackend:
    """Calls everyone a devotee, unless told otherwise, and describes the groups it is given."""

    name = "fake"
    model = "fake-1"

    def __init__(self, *replies: dict[str, Any] | BackendError) -> None:
        self.replies = list(replies)
        self.asked: list[list[dict[str, Any]]] = []
        self.described: list[dict[str, Any]] = []

    def ask(self, instructions: str, data: str, schema: dict[str, Any]) -> Answer:
        people = json.loads(data)
        if isinstance(people, dict):
            self.described.append(people)
            return Answer(self.describe(people), input_tokens=10, output_tokens=5)
        self.asked.append(people)
        reply = self.replies.pop(0) if self.replies else devotees(len(people))
        if isinstance(reply, BackendError):
            raise reply
        return Answer(reply, input_tokens=10, output_tokens=5)

    def describe(self, request: dict[str, Any]) -> dict[str, Any]:
        lists = {
            "sounds_like": ["an invented line"],
            "wants": ["close shots"],
            "leaves_when": ["bad sound"],
            "shares_when": ["a big chorus"],
        }
        groups = [{"group": g["group"], "who": "people", **lists} for g in request["groups"]]
        return {"summary": "a summary", "groups": groups, "criticism": []}


def entry(person: int, *types: tuple[str, int], reason: str | None = None) -> dict[str, Any]:
    found = [{"type": type_id, "comment": comment} for type_id, comment in types]
    return {"person": person, "types": found, "no_type_reason": reason}


def devotees(count: int) -> dict[str, Any]:
    return {"people": [entry(n, ("devotee", 1)) for n in range(1, count + 1)]}


# --- what the AI is asked


def test_the_types_file_is_complete() -> None:
    fan_types = load_fan_types()
    assert len(fan_types.types) == 30
    assert all(t.definition for t in fan_types.types)


def test_instructions_hold_the_artist_and_every_type() -> None:
    fan_types = load_fan_types()
    text = build_instructions("Artist", fan_types)
    assert all(f"- {t.id}: {t.definition}" in text for t in fan_types.types)
    assert "{" not in text


def test_people_are_numbered_and_never_identified() -> None:
    text = describe(make_evidence().fans[:2], {"p1": "Song"})
    assert json.loads(text)[1] == {
        "person": 2,
        "comments": [{"comment": 1, "video": "Song", "text": "text 1"}],
    }
    assert "fan1" not in text


# --- what is accepted


def read(*entries: dict[str, Any], people: int = 2) -> dict[str, tuple[list[str], str | None]]:
    group = make_evidence(people).fans
    reviews = read_answer({"people": list(entries)}, group, load_fan_types())
    return {r.person: ([t.type for t in r.types], r.no_type_reason) for r in reviews}


def test_only_proven_known_types_are_kept() -> None:
    assert read(entry(1, ("devotee", 1), ("joker", 9), ("made_up", 1), ("devotee", 1))) == {
        "fan0": (["devotee"], None)
    }


def test_at_most_three_types() -> None:
    types = [("devotee", 1), ("joker", 1), ("critic", 1), ("dancer", 1)]
    assert read(entry(1, *types)) == {"fan0": (["devotee", "joker", "critic"], None)}


def test_a_person_needs_a_type_or_a_reason() -> None:
    assert read(entry(1, reason="too_little"), entry(2)) == {"fan0": ([], "too_little")}


def test_unknown_and_repeated_people_are_ignored() -> None:
    answers = read(entry(1, ("joker", 1)), entry(1, ("critic", 1)), entry(7, ("joker", 1)))
    assert answers == {"fan0": (["joker"], None)}


# --- a whole run


def test_everyone_is_reviewed_in_groups() -> None:
    backend = FakeBackend()
    result = profile(make_evidence(5), backend, SETTINGS)
    assert sorted(len(people) for people in backend.asked) == [1, 2, 2]
    assert (result.status, result.people.audience) == ("done", 5)
    bond = result.audience[0]
    assert (bond.group, bond.share, bond.known.mostly) == ("bond", 1, ["devotee"])
    assert bond.known.proof[0] == "c4"  # the most liked
    usage = result.made_by.usage
    assert (usage.calls, usage.input_tokens, usage.output_tokens) == (
        4,
        40,
        20,
    )  # 3 reviews, 1 description


def test_the_result_has_no_comment_text() -> None:
    result = profile(make_evidence(), FakeBackend(), SETTINGS)
    assert "text 1" not in result.model_dump_json()


def test_skipped_people_are_asked_about_again() -> None:
    backend = FakeBackend({"people": [entry(1, ("joker", 1))]})
    result = profile(make_evidence(2), backend, SETTINGS)
    assert [len(people) for people in backend.asked] == [2, 1]
    assert (result.status, result.people.audience) == ("done", 2)


def test_one_failed_call_is_made_up_for() -> None:
    backend = FakeBackend(BackendError("timeout"), {"people": "nonsense"})
    result = profile(make_evidence(5), backend, SETTINGS)
    assert (result.status, result.people.audience) == ("done", 5)


def test_a_fatal_error_stops_the_run_and_keeps_what_there_is() -> None:
    saved: list[Reviews] = []
    backend = FakeBackend(devotees(1), BackendError("wrong key", fatal=True))
    with pytest.raises(BackendError, match="wrong key"):
        profile(make_evidence(5), backend, ONE_BY_ONE, save=saved.append)
    assert len(backend.asked) == 2
    assert len(saved[-1].people) == 1


def test_calls_that_keep_failing_stop_the_run() -> None:
    backend = FakeBackend(*[BackendError("timeout")] * 10)
    result = profile(make_evidence(10), backend, ONE_BY_ONE)
    assert len(backend.asked) <= 10  # no second round
    assert (result.status, result.people.not_reviewed) == ("partial", 10)


def test_there_is_a_time_limit() -> None:
    backend = FakeBackend()
    late = ONE_BY_ONE.model_copy(update={"review_time_limit_s": -1})
    assert profile(make_evidence(5), backend, late).people.not_reviewed == 5
    assert backend.asked == []


def test_a_stopped_run_continues_where_it_was() -> None:
    saved: list[Reviews] = []
    failing = FakeBackend(devotees(1), BackendError("limit reached", fatal=True))
    with pytest.raises(BackendError):
        profile(make_evidence(5), failing, ONE_BY_ONE, save=saved.append)

    backend = FakeBackend()
    result = profile(make_evidence(5), backend, ONE_BY_ONE, reviews=saved[-1])
    assert len(backend.asked) == 4
    assert result.status == "done"


def test_answers_about_another_artist_are_not_continued() -> None:
    saved: list[Reviews] = []
    profile(make_evidence(2), FakeBackend(), SETTINGS, save=saved.append)
    other = make_evidence(2).model_copy(update={"artist_name": "Somebody Else"})
    backend = FakeBackend()
    profile(other, backend, SETTINGS, reviews=saved[-1])
    assert len(backend.asked) == 1


def test_a_sample_is_random_but_always_the_same() -> None:
    first, second = FakeBackend(), FakeBackend()
    few = SETTINGS.model_copy(update={"review_people": 6})
    for backend in (first, second):
        assert profile(make_evidence(40), backend, few).people.read == 6
    key = lambda people: people[0]["comments"][0]["text"]  # noqa: E731
    assert sorted(first.asked, key=key) == sorted(second.asked, key=key)
    everyone = SETTINGS.model_copy(update={"review_people": 0})
    assert profile(make_evidence(40), FakeBackend(), everyone).people.read == 40


def test_a_later_run_reads_mostly_the_same_people() -> None:
    """YouTube returns other comments each time. The result shouldn't change because of that."""
    before, after = make_evidence(1000), make_evidence(1050)
    del after.fans[100:150]
    first = {fan.key for fan in pick_people(before, 100)}
    second = {fan.key for fan in pick_people(after, 100)}
    assert len(first & second) >= 85


def test_the_limit_is_per_platform() -> None:
    evidence = make_evidence(30)
    for fan in evidence.fans[:5]:
        fan.platform = "tiktok"
    picked = [fan.platform for fan in pick_people(evidence, 10)]
    assert (picked.count("youtube"), picked.count("tiktok")) == (10, 5)
    assert len(pick_people(evidence, 0)) == 30


# --- describing the groups


def test_the_result_always_has_the_same_groups() -> None:
    result = profile(make_evidence(), FakeBackend(), SETTINGS)
    groups = [group.group for group in result.audience]
    assert sorted(groups) == ["bond", "community", "craft", "energy", "feelings"]
    assert result.summary == "a summary"
    bond, empty = result.audience[0], result.audience[1]
    assert bond.assumed and bond.assumed.wants == ["close shots"]
    assert (empty.share, empty.known.people, empty.assumed) == (
        0,
        0,
        None,
    )  # nothing made up about nobody


def test_only_groups_with_people_are_described() -> None:
    backend = FakeBackend()
    profile(make_evidence(), backend, SETTINGS)
    [request] = backend.described
    assert [group["group"] for group in request["groups"]] == ["bond"]
    assert "fan1" not in json.dumps(request)


def test_real_comments_never_end_up_in_the_result() -> None:
    evidence = make_evidence(2)
    evidence.fans[0].comments[0].text = "I drove nine hours to see this show!"

    class Copying(FakeBackend):
        def describe(self, request: dict[str, Any]) -> dict[str, Any]:
            content = super().describe(request)
            content["groups"][0]["sounds_like"] = [
                "i drove nine hours to see this SHOW",
                "Honestly, I drove nine hours to see this show, and more",
                "I would cross the country for this",
            ]
            return content

    result = profile(evidence, Copying(), SETTINGS)
    assert result.audience[0].known.sounds_like == ["I would cross the country for this"]


def test_a_failed_description_keeps_the_numbers() -> None:
    class Silent(FakeBackend):
        def describe(self, request: dict[str, Any]) -> dict[str, Any]:
            raise BackendError("no answer")

    result = profile(make_evidence(), Silent(), SETTINGS)
    assert (result.status, result.summary) == ("partial", None)
    bond = result.audience[0]
    assert (bond.share, bond.assumed) == (1, None)
    assert bond.known.who == load_fan_types().groups["bond"].definition


def test_a_description_must_cover_every_group() -> None:
    class Forgetful(FakeBackend):
        def describe(self, request: dict[str, Any]) -> dict[str, Any]:
            return {"summary": "a summary", "groups": [], "criticism": []}

    backend = Forgetful()
    assert profile(make_evidence(), backend, SETTINGS).status == "partial"
    assert len(backend.described) == 3  # asked again before giving up


@pytest.mark.parametrize("field", ["sounds_like", "wants", "leaves_when", "shares_when"])
def test_a_group_without_one_of_its_lists_is_asked_about_again(field: str) -> None:
    """The app refuses a whole persona set when one card has an empty list."""

    class FirstIncomplete(FakeBackend):
        def describe(self, request: dict[str, Any]) -> dict[str, Any]:
            content = super().describe(request)
            if len(self.described) == 1:
                content["groups"][0][field] = []
            return content

    backend = FirstIncomplete()
    assert profile(make_evidence(), backend, SETTINGS).status == "done"
    assert len(backend.described) == 2


def test_lines_that_point_to_somebody_are_left_out() -> None:
    class Naming(FakeBackend):
        def describe(self, request: dict[str, Any]) -> dict[str, Any]:
            content = super().describe(request)
            content["groups"][0]["wants"] = ["more of @some.fan", "see www.example.com", "crowd"]
            content["criticism"] = ["write to fan@example.com", "too much autotune"]
            return content

    result = profile(make_evidence(), Naming(), SETTINGS)
    assert result.audience[0].assumed and result.audience[0].assumed.wants == ["crowd"]
    assert result.avoid.about == ["too much autotune"]


def test_the_description_is_written_in_the_events_language() -> None:
    backend = FakeBackend()
    profile(make_evidence(), backend, SETTINGS, language="ro")
    assert backend.described[0]["language"] == "ro"


def test_a_saved_description_is_reused_for_the_same_people() -> None:
    saved: list[Reviews] = []
    first = profile(make_evidence(), FakeBackend(), SETTINGS, save=saved.append)
    backend = FakeBackend()
    second = profile(make_evidence(), backend, SETTINGS, reviews=saved[-1])
    assert (backend.asked, backend.described) == ([], [])
    assert first.model_copy(update={"generated_at": None}) == second.model_copy(
        update={"generated_at": None}
    )

    more = make_evidence(6)
    profile(more, backend, SETTINGS, reviews=saved[-1])
    assert (len(backend.asked), len(backend.described)) == (
        1,
        1,
    )  # one new person, so described again


# --- the backends


def fake_codex(folder: Path, body: str) -> str:
    """A stand-in for the codex command that runs `body` with its arguments in `args`."""
    script = folder / "codex"
    script.write_text(
        f"#!{sys.executable}\nimport json, sys\nargs, text = sys.argv, sys.stdin.read()\n{body}"
    )
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return str(script)


def test_codex_answers(tmp_path: Path) -> None:
    body = """
schema = json.load(open(args[args.index("--output-schema") + 1]))
answer = {"schema": schema, "text": text, "args": args}
json.dump(answer, open(args[args.index("--output-last-message") + 1], "w"))
print(json.dumps({"type": "turn.completed", "usage": {"input_tokens": 7, "output_tokens": 3}}))
"""
    backend = CodexBackend("some-model", 20, fake_codex(tmp_path, body))
    answer = backend.ask("instructions", "data", {"type": "object"})
    assert answer.content["schema"] == {"type": "object"}
    assert answer.content["text"] == "instructions\n\ndata"
    assert (answer.input_tokens, answer.output_tokens) == (7, 3)
    args = answer.content["args"]
    assert args[args.index("--model") + 1] == "some-model"
    assert "instructions" not in args  # fan comments never show up in the process list


def test_codex_cannot_use_tools(tmp_path: Path) -> None:
    body = 'json.dump(args, open(args[args.index("--output-last-message") + 1], "w"))'
    args: Any = CodexBackend(None, 20, fake_codex(tmp_path, body)).ask("i", "d", {}).content
    disabled = {args[i + 1] for i, arg in enumerate(args) if arg == "--disable"}
    assert {"shell_tool", "unified_exec", "apps", "browser_use", "computer_use"} <= disabled
    assert args[args.index("--sandbox") + 1] == "read-only"


def test_codex_failures_are_explained(tmp_path: Path) -> None:
    event = '{"type": "turn.failed", "error": {"message": "limit reached"}}'
    body = f"print({event!r}); sys.exit(1)"
    with pytest.raises(BackendError, match="limit reached"):
        CodexBackend(None, 20, fake_codex(tmp_path, body)).ask("i", "d", {})
    with pytest.raises(BackendError, match="within 1 s"):
        CodexBackend(None, 1, fake_codex(tmp_path, "import time; time.sleep(5)")).ask("i", "d", {})
    with pytest.raises(BackendError, match="not found") as missing:
        CodexBackend(None, 1, str(tmp_path / "nothing")).ask("i", "d", {})
    assert missing.value.fatal


def fake_claude(stop_reason: str, text: str) -> tuple[ClaudeBackend, list[dict[str, Any]]]:
    requests: list[dict[str, Any]] = []

    def create(**request: Any) -> SimpleNamespace:
        requests.append(request)
        blocks = [SimpleNamespace(type="thinking"), SimpleNamespace(type="text", text=text)]
        usage = SimpleNamespace(input_tokens=7, output_tokens=3)
        return SimpleNamespace(stop_reason=stop_reason, content=blocks, usage=usage)

    client: Any = SimpleNamespace(messages=SimpleNamespace(create=create))
    return ClaudeBackend(None, 20, None, client), requests


def test_claude_answers() -> None:
    backend, requests = fake_claude("end_turn", '{"people": []}')
    schema = answer_schema(load_fan_types())
    assert backend.ask("instructions", "data", schema) == Answer({"people": []}, 7, 3)
    [request] = requests
    assert (request["model"], request["system"]) == ("claude-haiku-5-5", "instructions")
    assert request["output_config"]["format"] == {"type": "json_schema", "schema": schema}


@pytest.mark.parametrize(
    ("stop_reason", "text"), [("max_tokens", "{"), ("refusal", ""), ("end_turn", "oops")]
)
def test_claude_failures(stop_reason: str, text: str) -> None:
    with pytest.raises(BackendError):
        fake_claude(stop_reason, text)[0].ask("i", "d", {})


def fake_openai(status: int, payload: dict[str, Any]) -> tuple[OpenAIBackend, list[httpx.Request]]:
    requests: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(status, json=payload)

    client = httpx.Client(base_url="https://api.test/v1", transport=httpx.MockTransport(handle))
    return OpenAIBackend(None, 20, "test-key", client), requests


def openai_reply(content: str, finish_reason: str = "stop", **message: Any) -> dict[str, Any]:
    return {
        "choices": [{"message": {"content": content, **message}, "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": 7, "completion_tokens": 3},
    }


def test_openai_answers() -> None:
    backend, requests = fake_openai(200, openai_reply('{"people": []}'))
    schema = answer_schema(load_fan_types())
    assert backend.ask("instructions", "data", schema) == Answer({"people": []}, 7, 3)
    [request] = requests
    body = json.loads(request.content)
    assert request.url.path == "/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer test-key"
    assert body["model"] == "gpt-6-luna"
    assert [m["role"] for m in body["messages"]] == ["system", "user"]
    assert body["response_format"]["json_schema"] == {
        "name": "answer",
        "schema": schema,
        "strict": True,
    }


@pytest.mark.parametrize(
    ("status", "payload", "fatal"),
    [
        (401, {"error": {"message": "Incorrect API key provided"}}, True),
        (400, {"error": {"message": "Invalid schema"}}, True),
        (429, {"error": {"message": "Rate limit reached"}}, False),
        (503, {}, False),
        (200, openai_reply("{", "length"), False),
        (200, openai_reply("", refusal="I can't help with that."), False),
        (200, openai_reply("oops"), False),
    ],
)
def test_openai_failures(status: int, payload: dict[str, Any], fatal: bool) -> None:
    with pytest.raises(BackendError) as caught:
        fake_openai(status, payload)[0].ask("i", "d", {})
    assert caught.value.fatal is fatal


def test_openai_needs_a_key() -> None:
    with pytest.raises(BackendError) as caught:
        OpenAIBackend(None, 20, None)
    assert caught.value.fatal


# --- settings and command line


def test_settings_come_from_the_environment(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)  # away from any real .env
    for name in ("YOUTUBE_API_KEY", "ANON_SALT", "REVIEW_MODEL", "REVIEW_PEOPLE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("YOUTUBE_API_KEY", "secret-key")
    monkeypatch.setenv("ANON_SALT", "")
    monkeypatch.setenv("REVIEW_PEOPLE", "many")
    with pytest.raises(IngestionError) as caught:
        load_settings()
    assert caught.value.message == "Missing or invalid settings: ANON_SALT, REVIEW_PEOPLE."

    monkeypatch.setenv("ANON_SALT", "secret-salt")
    monkeypatch.setenv("REVIEW_PEOPLE", "")
    settings = load_settings()
    assert (settings.review_people, settings.review_model) == (300, None)
    assert "secret" not in repr(settings)


def test_command_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(command, "load_settings", lambda: SETTINGS)
    monkeypatch.setattr(command, "create_backend", lambda settings: FakeBackend())
    Path("people.json").write_text(make_evidence().model_dump_json())

    assert command.main(["people.json", "--people", "3", "--check", "check.csv"]) == 0
    assert json.loads(capsys.readouterr().out)["people"]["read"] == 3
    assert len(Reviews.model_validate_json(Path("reviews.json").read_text()).people) == 3
    sheet = Path("check.csv").read_text(encoding="utf-8-sig")
    assert "devotee" in sheet and "• text" in sheet
    assert "Song" not in sheet  # only what people wrote, not the video it was on

    other = make_evidence().model_copy(update={"artist_name": "Somebody Else"})
    Path("other.json").write_text(other.model_dump_json())
    assert command.main(["other.json"]) == 2  # reviews.json belongs to the first artist
    assert "another artist" in capsys.readouterr().err


def test_people_without_an_author_id_are_kept_apart() -> None:
    comment = {"post_id": "p1", "text": "hi"}
    fans = [
        Fan.model_validate({"author_hash": None, "comments": [{"id": i, **comment}]}) for i in "ab"
    ]
    assert [fan.key for fan in fans] == ["a", "b"]
