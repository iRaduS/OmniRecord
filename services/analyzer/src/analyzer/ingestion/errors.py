"""Errors the scrapers may raise on purpose."""


class IngestionError(Exception):
    """Stop and report a failure the organizer will see.

    `code` is snake_case (`account_not_found`, `rate_limited`). `message` is shown in the admin:
    never put a fan's name, handle or comment in it. With `retryable=True` the job is retried with
    backoff (10 s, 60 s, 5 min, 5 min) before it is reported as failed.
    """

    def __init__(self, code: str, message: str, *, retryable: bool = False):
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable
