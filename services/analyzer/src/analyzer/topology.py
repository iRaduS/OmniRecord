"""RabbitMQ names and retry policy.

Mirror of packages/queue/src/topology.ts and retry.ts: change both together.
The API asserts the topology; this worker only declares its queues passively.
"""

from dataclasses import dataclass
from typing import Literal

EXCHANGE_JOBS = "omnirecord.jobs"
EXCHANGE_RETRY = "omnirecord.retry"
EXCHANGE_DLX = "omnirecord.dlx"
EXCHANGE_EVENTS = "omnirecord.events"

RETRY_DELAYS_MS: tuple[int, ...] = (10_000, 60_000, 300_000)
DEFAULT_MAX_ATTEMPTS = 5

# Job types the analyzer image can consume (JOB_CONSUMERS in packages/contracts/src/jobs.ts).
ANALYZER_JOB_TYPES: tuple[str, ...] = ("media.probe", "candidate.analyze", "ingestion.request")


def job_queue(job_type: str) -> str:
    return f"jobs.{job_type}"


def retry_routing_key(job_type: str, delay_ms: int) -> str:
    return f"{job_type}.{delay_ms}"


def result_routing_key(job_type: str) -> str:
    """Routing key of a job's result on EXCHANGE_EVENTS (analyzerResultRoutingKey in TS)."""
    return f"results.analyzer.{job_type}"


@dataclass(frozen=True)
class RetryDecision:
    kind: Literal["retry", "dead"]
    exchange: str
    routing_key: str
    delay_ms: int | None = None
    next_attempt: int | None = None


def decide_retry(
    job_type: str,
    attempt: int,
    *,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    retryable: bool = True,
) -> RetryDecision:
    """What to do after attempt `attempt` (1-based) failed. Pure."""
    if not retryable or attempt >= max_attempts:
        return RetryDecision(kind="dead", exchange=EXCHANGE_DLX, routing_key=job_type)
    delay_ms = RETRY_DELAYS_MS[min(attempt - 1, len(RETRY_DELAYS_MS) - 1)]
    return RetryDecision(
        kind="retry",
        exchange=EXCHANGE_RETRY,
        routing_key=retry_routing_key(job_type, delay_ms),
        delay_ms=delay_ms,
        next_attempt=attempt + 1,
    )
