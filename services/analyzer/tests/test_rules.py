from analyzer.topology import EXCHANGE_DLX, decide_retry
from analyzer.validation import ProbeFacts, check_probed_clip


def test_retry_backs_off_then_dead_letters():
    delays = [decide_retry("media.probe", attempt).delay_ms for attempt in (1, 2, 3, 4)]
    assert delays == [10_000, 60_000, 300_000, 300_000]
    dead = decide_retry("media.probe", 5)
    assert dead.kind == "dead"
    assert dead.exchange == EXCHANGE_DLX
    assert dead.routing_key == "media.probe"


def test_non_retryable_dead_letters_immediately():
    assert decide_retry("candidate.analyze", 1, retryable=False).kind == "dead"


def test_retry_matches_typescript_routing_keys():
    decision = decide_retry("media.probe", 1)
    assert decision.routing_key == "media.probe.10000"
    assert decision.next_attempt == 2


def test_clip_duration_tolerance():
    assert check_probed_clip(ProbeFacts(duration_s=15.2, size_bytes=10, has_video=True)) is None
    too_long = ProbeFacts(duration_s=15.3, size_bytes=10, has_video=True)
    assert check_probed_clip(too_long) == "too_long"


def test_clip_without_video_or_duration():
    assert check_probed_clip(ProbeFacts(3.0, 10, has_video=False)) == "no_video_stream"
    assert check_probed_clip(ProbeFacts(None, 10, has_video=True)) == "unreadable"
    assert check_probed_clip(ProbeFacts(float("nan"), 10, has_video=True)) == "unreadable"
