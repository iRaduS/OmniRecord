"""Webhooks to OmniRecord (``docs/contracts/README.md``): HMAC-SHA256 signature, stable event ids, durable outbox.

Every event is written to the outbox first and delivered by :class:`Sender`; a non-2xx answer or a network error is
retried after 1 min, 5 min, 15 min, then hourly for up to 24 h. Retries carry the same event id and the same bytes.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
import threading
import time
import uuid
from typing import Any, Dict, Optional

import requests

from omnimix.service.store import Store, iso_now

NAMESPACE = uuid.UUID("6f1c7d0e-7a0e-4b8e-9c55-1b1f3f2a9e41")
log = logging.getLogger("omnimix.service.webhooks")


def sign(secret: bytes, body: bytes, t: Optional[int] = None) -> str:
    """``t=<unix s>,v1=<hex HMAC-SHA256(secret, "<t>." + body)>``."""
    t = int(time.time()) if t is None else t
    mac = hmac.new(secret, f"{t}.".encode() + body, hashlib.sha256).hexdigest()
    return f"t={t},v1={mac}"


def event_id(job_id: str, attempt: int, kind: str, key: str = "") -> str:
    """Deterministic per (job, attempt, event, key): a re-emitted event dedupes on the platform."""
    return str(uuid.uuid5(NAMESPACE, f"{job_id}:{attempt}:{kind}:{key}"))


def envelope(eid: str, kind: str, job_id: str, data: Dict[str, Any]) -> bytes:
    body = {"eventId": eid, "type": kind, "jobId": job_id, "occurredAt": iso_now(), "data": data}
    return json.dumps(body, separators=(",", ":")).encode()


def emit(store: Store, url: Optional[str], job_id: str, attempt: int, kind: str, data: Dict[str, Any],
         key: str = "") -> None:
    """Queue one webhook (no-op without a callback URL: the platform then polls ``GET /v1/jobs``)."""
    if not url:
        return
    eid = event_id(job_id, attempt, kind, key)
    store.enqueue_event(eid, job_id, url, envelope(eid, kind, job_id, data))


class Sender(threading.Thread):
    """Delivers due outbox events, oldest first."""

    def __init__(self, store: Store, secret: str, interval_s: float = 1.0) -> None:
        super().__init__(name="webhook-sender", daemon=True)
        self.store, self.secret, self.interval_s = store, secret.encode(), interval_s
        self.http = requests.Session()
        self.stopping = threading.Event()

    def run(self) -> None:
        while not self.stopping.is_set():
            for row in self.store.due_events(time.time()):
                self.deliver(row)
            self.stopping.wait(self.interval_s)

    def deliver(self, row: Any) -> None:
        body = bytes(row["body"])
        headers = {"Content-Type": "application/json", "X-OmniRecord-Event-Id": row["event_id"],
                   "X-OmniRecord-Signature": sign(self.secret, body)}
        try:
            r = self.http.post(row["url"], data=body, headers=headers, timeout=15)
            if 200 <= r.status_code < 300:
                self.store.delivered(row["event_id"])
                return
            problem = f"HTTP {r.status_code}"
        except requests.RequestException as e:
            problem = type(e).__name__
        at = self.store.delivery_failed(row["event_id"], problem)
        log.warning("webhook %s for job %s not delivered (%s); %s", row["event_id"], row["job_id"], problem,
                    "given up" if at is None else f"retry in {at - time.time():.0f} s")
