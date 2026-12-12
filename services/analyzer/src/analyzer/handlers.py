"""Job handlers. Real implementations land with M1 (media.probe) and M4 (candidate.analyze)."""

from collections.abc import Callable

from analyzer.envelope import JobEnvelope


class NonRetryableJobError(Exception):
    """Raise to dead-letter a job immediately instead of retrying it."""


def media_probe(envelope: JobEnvelope) -> dict:
    raise NonRetryableJobError("media.probe is not implemented yet (M1)")


def candidate_analyze(envelope: JobEnvelope) -> dict:
    raise NonRetryableJobError("candidate.analyze is not implemented yet (M4)")


HANDLERS: dict[str, Callable[[JobEnvelope], dict]] = {
    "media.probe": media_probe,
    "candidate.analyze": candidate_analyze,
}
