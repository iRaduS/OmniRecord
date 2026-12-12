"""Presigned-URL transfers: inputs from and candidates to OmniRecord's S3, streamed, with retries."""
from __future__ import annotations

import hashlib
import os
import shutil
import time
from pathlib import Path
from typing import Optional
from urllib.parse import urlsplit

import requests

CHUNK = 1 << 20


class TransferError(RuntimeError):
    def __init__(self, message: str, retryable: bool) -> None:
        super().__init__(message)
        self.retryable = retryable


def _retry(fn, tries: int, base_s: float = 5.0, cap_s: float = 60.0):
    """Retry network errors and 5xx with capped exponential backoff (s); 4xx (e.g. an expired URL) fail at once."""
    for i in range(tries):
        try:
            return fn()
        except TransferError as e:
            if not e.retryable or i == tries - 1:
                raise
        except requests.RequestException as e:
            if i == tries - 1:
                raise TransferError(f"{type(e).__name__}", True) from e
        time.sleep(min(cap_s, base_s * 2 ** i))


def object_id(url: str) -> str:
    """Stable id of a presigned object: its path without the signature (the key holds the clip or track id)."""
    return hashlib.sha256(urlsplit(url).path.encode()).hexdigest()[:24]


def fetch(url: str, dest: Path, cache: Path, sha256: Optional[str] = None) -> Path:
    """Download through a cache keyed by ``object_id``; ``dest`` is a hard link (or copy) of the cached file."""
    cached = download(url, cache / object_id(url), sha256)
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(cached, dest)
        except OSError:
            shutil.copyfile(cached, dest)
    return dest


def download(url: str, dest: Path, sha256: Optional[str] = None, timeout_s: float = 120) -> Path:
    """GET ``url`` to ``dest`` (atomic rename); checks the SHA-256 when given."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return dest

    def once() -> Path:
        tmp = dest.with_name(f".{dest.name}.{os.getpid()}.part")
        digest = hashlib.sha256()
        with requests.get(url, stream=True, timeout=timeout_s) as r:
            if r.status_code != 200:
                raise TransferError(f"GET {dest.name}: HTTP {r.status_code}", r.status_code >= 500)
            with open(tmp, "wb") as fh:
                for chunk in r.iter_content(CHUNK):
                    fh.write(chunk)
                    digest.update(chunk)
        if sha256 and digest.hexdigest() != sha256.lower():
            tmp.unlink(missing_ok=True)
            raise TransferError(f"GET {dest.name}: SHA-256 mismatch", False)
        os.replace(tmp, dest)
        return dest

    return _retry(once, tries=6)


def upload(url: str, path: Path, content_type: str, timeout_s: float = 600) -> None:
    """PUT a file to a presigned URL with the Content-Type the URL was signed for."""
    def once() -> None:
        with open(path, "rb") as fh:
            r = requests.put(url, data=fh, headers={"Content-Type": content_type}, timeout=timeout_s)
        if not 200 <= r.status_code < 300:
            raise TransferError(f"PUT {path.name}: HTTP {r.status_code}", r.status_code >= 500)

    _retry(once, tries=10)
