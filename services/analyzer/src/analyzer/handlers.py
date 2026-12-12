"""Job type → handler. Real candidate.analyze lands with M4."""

from analyzer.envelope import JobEnvelope
from analyzer.jobs import JobContext, JobHandler, NonRetryableJobError
from analyzer.media.handler import media_probe, media_probe_failed
from analyzer.wire import WireModel


def candidate_analyze(envelope: JobEnvelope, ctx: JobContext) -> WireModel:
    raise NonRetryableJobError("candidate.analyze is not implemented yet (M4)")


HANDLERS: dict[str, JobHandler] = {
    "media.probe": JobHandler(run=media_probe, failed=media_probe_failed),
    "candidate.analyze": JobHandler(run=candidate_analyze),
}
