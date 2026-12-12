"""Job runner: one job at a time (it uses every GPU), each attempt in its own engine subprocess.

The runner forwards the engine's progress, PUTs each finished candidate to the presigned URLs of the latest
submission, then sends ``candidate.ready``. A restart re-queues the running job; candidates this attempt already
uploaded are skipped. Cancelling kills the engine's process group (bridge workers included).
"""
from __future__ import annotations

import json
import logging
import os
import signal
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Dict, Optional

from omnimix.service.config import Settings
from omnimix.service.store import Store
from omnimix.service.transfer import TransferError, upload
from omnimix.service.webhooks import emit

log = logging.getLogger("omnimix.service.runner")
PROGRESS_STEP = 0.05


class Runner(threading.Thread):
    def __init__(self, store: Store, settings: Settings) -> None:
        super().__init__(name="job-runner", daemon=True)
        self.store, self.settings = store, settings
        self.stopping = threading.Event()
        self.proc: Optional[subprocess.Popen] = None
        self.unsent: Dict[int, Dict[str, Any]] = {}

    def run(self) -> None:
        while not self.stopping.is_set():
            claimed = self.store.claim()
            if claimed is None:
                self.stopping.wait(2.0)
                continue
            job_id, attempt = claimed
            try:
                self.run_job(job_id, attempt)
            except Exception as e:  # noqa: BLE001
                log.exception("job %s attempt %s crashed the runner", job_id, attempt)
                self.fail(job_id, attempt, "runner_error", f"{type(e).__name__}: {e}"[:300], True)

    def stop(self) -> None:
        self.stopping.set()
        self.kill()

    def kill(self) -> None:
        if self.proc and self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
                self.proc.wait(timeout=30)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass

    def callback(self, job_id: str) -> Optional[str]:
        return self.store.request(job_id).callbackUrl

    def fail(self, job_id: str, attempt: int, code: str, message: str, retryable: bool) -> None:
        err = {"code": code, "message": message}
        self.store.finish(job_id, "failed", err)
        emit(self.store, self.callback(job_id), job_id, attempt, "job.failed", {**err, "retryable": retryable})
        log.warning("job %s attempt %s failed: %s %s", job_id, attempt, code, message)

    def run_job(self, job_id: str, attempt: int) -> None:
        req = self.store.request(job_id)
        work = self.settings.root / "jobs" / job_id / f"a{attempt}"
        work.mkdir(parents=True, exist_ok=True)
        done = {c["index"] for c in self.store.uploaded(job_id, attempt)}
        (work / "request.json").write_text(req.model_dump_json())
        (work / "options.json").write_text(json.dumps({
            "gpus": self.settings.gpus, "bridge_res": self.settings.bridge_res,
            "bridge_steps": self.settings.bridge_steps, "skip": sorted(done),
            "model_version": self.settings.model_version}))
        emit(self.store, req.callbackUrl, job_id, attempt, "job.started", {"modelVersion": self.settings.model_version})
        env = dict(os.environ, OMNIMIX_CACHE=str(self.settings.root / "cache"))
        with open(work / "engine.stderr.log", "ab") as err:
            self.proc = subprocess.Popen([sys.executable, "-m", "omnimix.service.engine", str(work)],
                                         stdout=subprocess.PIPE, stderr=err, env=env, start_new_session=True,
                                         text=True, bufsize=1)
            terminal = self.follow(job_id, attempt, self.proc)
            rc = self.proc.wait()
        self.proc = None
        if self.stopping.is_set():
            return
        if self.store.cancel_requested(job_id):
            self.store.finish(job_id, "cancelled")
        elif not terminal:
            self.fail(job_id, attempt, "engine_crashed", f"the engine exited (rc={rc}) without a result", True)

    def follow(self, job_id: str, attempt: int, proc: subprocess.Popen) -> bool:
        sent = -1.0
        self.unsent = {}
        assert proc.stdout is not None
        for line in proc.stdout:
            if self.store.cancel_requested(job_id):
                self.kill()
                return False
            try:
                msg: Dict[str, Any] = json.loads(line)
            except ValueError:
                continue
            kind = msg.get("type")
            if kind == "stage":
                self.store.progress(job_id, msg["progress"], msg["stage"])
                if msg["progress"] - sent >= PROGRESS_STEP:
                    sent = msg["progress"]
                    emit(self.store, self.callback(job_id), job_id, attempt, "job.progress",
                         {"progress": msg["progress"], "stage": msg["stage"]}, key=f"{round(sent * 100)}")
            elif kind == "candidate":
                self.deliver(job_id, attempt, msg)
            elif kind == "candidate_failed":
                self.store.candidate(job_id, attempt, msg["index"], "failed")
            elif kind == "done":
                return self.complete(job_id, attempt, msg)
            elif kind == "error":
                self.fail(job_id, attempt, msg["code"], msg["message"], bool(msg.get("retryable")))
                return True
        return False

    def deliver(self, job_id: str, attempt: int, msg: Dict[str, Any]) -> bool:
        idx = int(msg["index"])
        target = self.store.request(job_id).upload(idx)
        try:
            upload(target.edlPutUrl, Path(msg["edl"]), "application/json")
            upload(target.videoPutUrl, Path(msg["video"]), "video/mp4")
        except TransferError as e:
            log.warning("job %s candidate %s: upload failed (%s); retried before completion", job_id, idx, e)
            self.store.candidate(job_id, attempt, idx, "failed", recipe=msg.get("recipe"))
            self.unsent[idx] = msg
            return False
        self.store.candidate(job_id, attempt, idx, "uploaded", msg["durationS"], msg["width"], msg["height"],
                             msg.get("recipe"))
        emit(self.store, self.callback(job_id), job_id, attempt, "candidate.ready",
             {"index": idx, "durationS": msg["durationS"], "width": msg["width"], "height": msg["height"],
              "edlUploaded": True}, key=str(idx))
        self.unsent.pop(idx, None)
        return True

    def complete(self, job_id: str, attempt: int, msg: Dict[str, Any]) -> bool:
        for pending in list(self.unsent.values()):
            self.deliver(job_id, attempt, pending)
        uploaded = self.store.uploaded(job_id, attempt)
        if not uploaded:
            self.fail(job_id, attempt, "no_candidates", "no candidate could be rendered and uploaded", True)
            return True
        stats = dict(msg.get("stats") or {})
        self.store.finish(job_id, "completed", stats={**stats, "modelVersion": msg.get("modelVersion")})
        emit(self.store, self.callback(job_id), job_id, attempt, "job.completed",
             {"candidates": uploaded, "modelVersion": msg.get("modelVersion"), "stats": stats})
        return True
