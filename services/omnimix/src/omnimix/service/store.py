"""Durable job store (SQLite): jobs keyed by the platform's ``jobId``, candidates per attempt, webhook outbox.

A job is created once per ``jobId``. Replaying the same submission returns the job; a different submission under a
known active ``jobId`` is a conflict; submitting a ``failed`` or ``cancelled`` job again starts a new attempt.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from omnimix.service.contract import JobRequest, error

ACTIVE = ("queued", "running")
RETRY_DELAYS_S = (60, 300, 900)
GIVE_UP_AFTER_S = 24 * 3600

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
  job_id TEXT PRIMARY KEY, attempt INTEGER NOT NULL, fingerprint TEXT NOT NULL, request TEXT NOT NULL,
  status TEXT NOT NULL, progress REAL NOT NULL DEFAULT 0, stage TEXT, error TEXT, stats TEXT,
  cancel_requested INTEGER NOT NULL DEFAULT 0, created_at REAL NOT NULL, updated_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS candidates (
  job_id TEXT NOT NULL, attempt INTEGER NOT NULL, idx INTEGER NOT NULL, status TEXT NOT NULL,
  duration_s REAL, width INTEGER, height INTEGER, recipe TEXT, PRIMARY KEY (job_id, attempt, idx));
CREATE TABLE IF NOT EXISTS outbox (
  event_id TEXT PRIMARY KEY, job_id TEXT NOT NULL, url TEXT NOT NULL, body BLOB NOT NULL,
  attempts INTEGER NOT NULL DEFAULT 0, next_at REAL NOT NULL, delivered_at REAL, gave_up INTEGER NOT NULL DEFAULT 0,
  last_error TEXT, created_at REAL NOT NULL);
"""


def next_delivery(attempts: int, created_at: float, now: float) -> Optional[float]:
    """When to retry a webhook after ``attempts`` failed deliveries (1 min, 5 min, 15 min, then hourly), or None."""
    delay = RETRY_DELAYS_S[attempts - 1] if attempts <= len(RETRY_DELAYS_S) else 3600
    at = now + delay
    return at if at - created_at <= GIVE_UP_AFTER_S else None


class Store:
    def __init__(self, path: Path, model_version: str = "omnimix-1") -> None:
        self.model_version = model_version
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(SCHEMA)

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                yield self._db
                self._db.execute("COMMIT")
            except BaseException:
                self._db.execute("ROLLBACK")
                raise

    def submit(self, req: JobRequest, fp: str, max_queue: int) -> Tuple[int, Dict[str, Any]]:
        """Create, replay, conflict or resubmit. Returns (HTTP status, body)."""
        jid, now, body = str(req.jobId), time.time(), req.model_dump_json()
        with self._tx() as db:
            row = db.execute("SELECT * FROM jobs WHERE job_id = ?", (jid,)).fetchone()
            busy = db.execute("SELECT COUNT(*) FROM jobs WHERE status IN ('queued', 'running')").fetchone()[0]
            if row is None or row["status"] in ("failed", "cancelled"):
                if busy >= max_queue:
                    return 503, error("busy", "OmniMix-1 has a full queue; retry later.", True)
                if row is None:
                    db.execute("INSERT INTO jobs (job_id, attempt, fingerprint, request, status, created_at, updated_at)"
                               " VALUES (?, 1, ?, ?, 'queued', ?, ?)", (jid, fp, body, now, now))
                else:
                    db.execute("UPDATE jobs SET attempt = attempt + 1, fingerprint = ?, request = ?, status = 'queued',"
                               " progress = 0, stage = NULL, error = NULL, stats = NULL, cancel_requested = 0,"
                               " updated_at = ? WHERE job_id = ?", (fp, body, now, jid))
                return 202, {"jobId": jid, "status": "queued"}
            if row["fingerprint"] != fp:
                return 409, error("job_conflict", "This jobId is already in use for a different submission.")
            if row["status"] in ACTIVE:
                db.execute("UPDATE jobs SET request = ?, updated_at = ? WHERE job_id = ?", (body, now, jid))
        return 200, self.view(jid)

    def view(self, job_id: str) -> Optional[Dict[str, Any]]:
        """The job as ``GET /v1/jobs/{jobId}`` returns it."""
        row = self._db.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        if row is None:
            return None
        cands = self._db.execute("SELECT * FROM candidates WHERE job_id = ? AND attempt = ? ORDER BY idx",
                                 (job_id, row["attempt"])).fetchall()
        return {
            "jobId": job_id, "status": row["status"], "progress": round(row["progress"], 4), "stage": row["stage"],
            "candidates": [{"index": c["idx"], "status": c["status"], "durationS": c["duration_s"],
                            "width": c["width"], "height": c["height"]} for c in cands if c["status"] == "uploaded"],
            "modelVersion": self.model_version,
            "error": json.loads(row["error"]) if row["error"] else None,
        }

    def request(self, job_id: str) -> JobRequest:
        row = self._db.execute("SELECT request FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        return JobRequest.model_validate_json(row["request"])

    def claim(self) -> Optional[Tuple[str, int]]:
        """Oldest queued job -> running. Returns (jobId, attempt)."""
        with self._tx() as db:
            row = db.execute("SELECT job_id, attempt FROM jobs WHERE status = 'queued' ORDER BY updated_at LIMIT 1"
                             ).fetchone()
            if row is None:
                return None
            db.execute("UPDATE jobs SET status = 'running', updated_at = ? WHERE job_id = ?",
                       (time.time(), row["job_id"]))
            return row["job_id"], row["attempt"]

    def requeue_running(self) -> List[str]:
        """After a restart: running jobs go back to the queue (their uploaded candidates are kept)."""
        with self._tx() as db:
            ids = [r[0] for r in db.execute("SELECT job_id FROM jobs WHERE status = 'running'").fetchall()]
            db.execute("UPDATE jobs SET status = 'queued', updated_at = ? WHERE status = 'running'", (time.time(),))
        return ids

    def progress(self, job_id: str, progress: float, stage: str) -> None:
        with self._tx() as db:
            db.execute("UPDATE jobs SET progress = MAX(progress, ?), stage = ?, updated_at = ? WHERE job_id = ?"
                       " AND status = 'running'", (progress, stage, time.time(), job_id))

    def candidate(self, job_id: str, attempt: int, idx: int, status: str, duration_s: Optional[float] = None,
                  width: Optional[int] = None, height: Optional[int] = None, recipe: Optional[dict] = None) -> None:
        with self._tx() as db:
            db.execute("INSERT INTO candidates (job_id, attempt, idx, status, duration_s, width, height, recipe)"
                       " VALUES (?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT (job_id, attempt, idx) DO UPDATE SET"
                       " status = excluded.status, duration_s = excluded.duration_s, width = excluded.width,"
                       " height = excluded.height, recipe = excluded.recipe",
                       (job_id, attempt, idx, status, duration_s, width, height, json.dumps(recipe or {})))

    def uploaded(self, job_id: str, attempt: int) -> List[Dict[str, Any]]:
        rows = self._db.execute("SELECT idx, duration_s FROM candidates WHERE job_id = ? AND attempt = ? AND"
                                " status = 'uploaded' ORDER BY idx", (job_id, attempt)).fetchall()
        return [{"index": r["idx"], "durationS": r["duration_s"]} for r in rows]

    def finish(self, job_id: str, status: str, err: Optional[Dict[str, Any]] = None,
               stats: Optional[Dict[str, Any]] = None) -> None:
        with self._tx() as db:
            db.execute("UPDATE jobs SET status = ?, error = ?, stats = ?, progress = CASE WHEN ? = 'completed'"
                       " THEN 1 ELSE progress END, updated_at = ? WHERE job_id = ?",
                       (status, json.dumps(err) if err else None, json.dumps(stats) if stats else None, status,
                        time.time(), job_id))

    def cancel(self, job_id: str) -> Optional[str]:
        """Queued jobs are cancelled at once; running ones are flagged for the runner. Returns the new status."""
        with self._tx() as db:
            row = db.execute("SELECT status FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if row is None:
                return None
            if row["status"] == "queued":
                db.execute("UPDATE jobs SET status = 'cancelled', updated_at = ? WHERE job_id = ?",
                           (time.time(), job_id))
                return "cancelled"
            if row["status"] == "running":
                db.execute("UPDATE jobs SET cancel_requested = 1 WHERE job_id = ?", (job_id,))
            return row["status"]

    def cancel_requested(self, job_id: str) -> bool:
        row = self._db.execute("SELECT cancel_requested FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        return bool(row and row[0])

    def queue_depth(self) -> int:
        return self._db.execute("SELECT COUNT(*) FROM jobs WHERE status IN ('queued', 'running')").fetchone()[0]

    def enqueue_event(self, event_id: str, job_id: str, url: str, body: bytes) -> None:
        """Add a webhook to the outbox; an event id already there is ignored (same event, same id)."""
        now = time.time()
        with self._tx() as db:
            db.execute("INSERT OR IGNORE INTO outbox (event_id, job_id, url, body, next_at, created_at)"
                       " VALUES (?, ?, ?, ?, ?, ?)", (event_id, job_id, url, body, now, now))

    def due_events(self, now: float, limit: int = 20) -> List[sqlite3.Row]:
        return self._db.execute("SELECT * FROM outbox WHERE delivered_at IS NULL AND gave_up = 0 AND next_at <= ?"
                                " ORDER BY created_at LIMIT ?", (now, limit)).fetchall()

    def delivered(self, event_id: str) -> None:
        with self._tx() as db:
            db.execute("UPDATE outbox SET delivered_at = ?, attempts = attempts + 1 WHERE event_id = ?",
                       (time.time(), event_id))

    def delivery_failed(self, event_id: str, message: str) -> Optional[float]:
        """Schedule the next try; returns its time, or None when the event is given up."""
        now = time.time()
        with self._tx() as db:
            row = db.execute("SELECT attempts, created_at FROM outbox WHERE event_id = ?", (event_id,)).fetchone()
            attempts = row["attempts"] + 1
            at = next_delivery(attempts, row["created_at"], now)
            db.execute("UPDATE outbox SET attempts = ?, next_at = ?, gave_up = ?, last_error = ? WHERE event_id = ?",
                       (attempts, at or now, int(at is None), message[:500], event_id))
        return at


def iso_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
