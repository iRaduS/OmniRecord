"""Job type → handler."""

from analyzer.candidate.handler import candidate_analyze, candidate_analyze_failed
from analyzer.ingestion.handler import ingestion_failed, ingestion_request
from analyzer.jobs import JobHandler, NonRetryableJobError
from analyzer.media.handler import media_probe, media_probe_failed

HANDLERS: dict[str, JobHandler] = {
    "media.probe": JobHandler(run=media_probe, failed=media_probe_failed),
    "ingestion.request": JobHandler(run=ingestion_request, failed=ingestion_failed),
    "candidate.analyze": JobHandler(run=candidate_analyze, failed=candidate_analyze_failed),
}

__all__ = ["HANDLERS", "NonRetryableJobError"]
