"""The ingestion.request job: validate the payload, run the persona builder, keep the raw data in
S3 under `ingestion/{requestId}/`, and return the result for `results.analyzer.ingestion.request`.

Idempotent: a ready result is also stored as `ingestion/{requestId}/result.json`, and a redelivered
job republishes it instead of scraping again.
"""

import json
import logging
import traceback

from pydantic import ValidationError

from analyzer.envelope import JobEnvelope
from analyzer.ingestion.errors import IngestionError
from analyzer.ingestion.host import describe_validation_error, ingest
from analyzer.ingestion.models import IngestionFailed, IngestionReady, IngestionRequest
from analyzer.ingestion.raw import RawStore, ingestion_prefix
from analyzer.jobs import JobContext, NonRetryableJobError
from analyzer.wire import WireModel

log = logging.getLogger("analyzer.ingestion")


class RetryableIngestionError(Exception):
    """A scrape failed in a way that may pass. The message is safe to log and show."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def safe_summary(error: BaseException) -> str:
    """Where an unexpected error came from, without its message (which may quote scraped data)."""
    frames = traceback.extract_tb(error.__traceback__)
    where = f" at {frames[-1].filename.rsplit('/', 1)[-1]}:{frames[-1].lineno}" if frames else ""
    return f"the persona builder raised {type(error).__name__}{where}"


def _request(envelope: JobEnvelope) -> IngestionRequest:
    try:
        return IngestionRequest.from_wire(envelope.payload)
    except ValidationError as error:
        message = f"invalid ingestion.request payload: {describe_validation_error(error)}"
        raise NonRetryableJobError(message, code="invalid_payload") from None


def ingestion_failed(
    envelope: JobEnvelope, code: str, message: str, retryable: bool
) -> IngestionFailed:
    request_id = envelope.payload.get("requestId")
    try:
        return IngestionFailed(
            request_id=request_id, code=code, message=message, retryable=retryable
        )
    except ValidationError:
        return IngestionFailed(code=code, message=message, retryable=retryable)


def ingestion_request(envelope: JobEnvelope, ctx: JobContext) -> WireModel:
    request = _request(envelope)
    prefix = ingestion_prefix(request.request_id)
    result_key = f"{prefix}result.json"

    stored = ctx.storage.get_bytes(result_key)
    if stored is not None:
        try:
            log.info("reusing the stored result of this request")
            return IngestionReady.from_wire(json.loads(stored))
        except (ValueError, ValidationError):
            log.warning("stored result is unreadable; building again")

    ctx.storage.put_bytes(
        f"{prefix}request.json", json.dumps(envelope.payload).encode(), "application/json"
    )
    raw = RawStore(ctx.storage, request.request_id)
    log.info(
        "building %d personas with %s (platforms: %s)",
        request.persona_count,
        ctx.settings.ingestion_impl,
        ", ".join(p for p, url in vars(request.links).items() if url) or "none",
    )
    try:
        result = ingest(request, raw, ctx.settings.ingestion_impl)
    except IngestionError as error:  # retryable by construction (ingest returns the others)
        raise RetryableIngestionError(error.code, error.message) from None
    except Exception as error:  # noqa: BLE001 - unknown scraper failures retry with backoff
        summary = safe_summary(error)
        log.warning("%s", summary)
        raise RetryableIngestionError("scraper_error", summary) from None

    if isinstance(result, IngestionFailed):
        raise NonRetryableJobError(result.message, code=result.code, result=result)
    ctx.storage.put_bytes(result_key, json.dumps(result.to_wire()).encode(), "application/json")
    return result
