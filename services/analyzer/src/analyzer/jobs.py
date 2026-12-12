"""What a job handler is, and the error that stops retries."""

from collections.abc import Callable
from dataclasses import dataclass

from analyzer.config import Settings
from analyzer.envelope import JobEnvelope
from analyzer.storage import Storage
from analyzer.wire import WireModel


class NonRetryableJobError(Exception):
    """Stop retrying this job now.

    If `result` is given, it is published as the job's result (for example a clip rejected as
    unreadable). Without one, the handler's failure result is published with `code`. Either way
    the envelope is copied to `jobs.<type>.dlq` for inspection.
    """

    def __init__(
        self, message: str, *, code: str = "non_retryable", result: WireModel | None = None
    ):
        super().__init__(message)
        self.code = code
        self.result = result


@dataclass(frozen=True)
class JobContext:
    """What handlers may use. No database, by design (CLAUDE.md)."""

    settings: Settings
    storage: Storage


@dataclass(frozen=True)
class JobHandler:
    """`run` returns the job's result. `failed(envelope, code, message, retryable)` builds the
    result published when the job can't finish; None means only the DLQ hears about it."""

    run: Callable[[JobEnvelope, JobContext], WireModel]
    failed: Callable[[JobEnvelope, str, str, bool], WireModel] | None = None
