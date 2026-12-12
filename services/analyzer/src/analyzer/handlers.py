"""Job type → handler. media.probe lands with M1, candidate.analyze with M4."""

from analyzer.envelope import JobEnvelope
from analyzer.jobs import JobContext, JobHandler, NonRetryableJobError
from analyzer.wire import WireModel


def media_probe(envelope: JobEnvelope, ctx: JobContext) -> WireModel:
    raise NonRetryableJobError("media.probe is not implemented yet (M1)")


def candidate_analyze(envelope: JobEnvelope, ctx: JobContext) -> WireModel:
    raise NonRetryableJobError("candidate.analyze is not implemented yet (M4)")


HANDLERS: dict[str, JobHandler] = {
    "media.probe": JobHandler(run=media_probe),
    "candidate.analyze": JobHandler(run=candidate_analyze),
}
