"""JSON log lines with the current job's ids. Never pass fan names, emails, IPs or tokens here."""

import json
import logging
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any

_job: ContextVar[dict[str, str] | None] = ContextVar("analyzer_job", default=None)


def set_job_context(**fields: str) -> None:
    """Tag every log line of the current thread with these ids (jobId, type, correlationId)."""
    _job.set(dict(fields))


def clear_job_context() -> None:
    _job.set(None)


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry: dict[str, Any] = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname.lower(),
            "service": "analyzer",
            "logger": record.name,
            "msg": record.getMessage(),
        }
        entry.update(_job.get() or {})
        if record.exc_info:
            entry["exc"] = self.formatException(record.exc_info)
        return json.dumps(entry, ensure_ascii=False)


def setup_logging(level: str) -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    logging.basicConfig(level=level.upper(), handlers=[handler], force=True)
    # pika logs every failed address (localhost tries ::1 first) at ERROR; the worker's own
    # "rabbitmq unavailable" warning covers real outages.
    logging.getLogger("pika").setLevel(logging.CRITICAL)
    logging.getLogger("botocore").setLevel(logging.WARNING)
    # httpx logs every URL it calls at INFO, with the search words and video ids in them.
    logging.getLogger("httpx").setLevel(logging.WARNING)
