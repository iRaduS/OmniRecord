"""Fetch a single metadata URL (allowlisted hosts only) to a local file, resumably-ish.

Usage: python -I r_meta_fetch.py <url> <out_path> [max_bytes]

Refuses files larger than ``max_bytes`` (default 100 MB) based on Content-Length.
Skips the download if ``out_path`` already exists with non-zero size.
"""
from __future__ import annotations

import os
import sys
import urllib.parse

import requests

ALLOWED = ("huggingface.co", "hf.co", "github.com", "raw.githubusercontent.com", "api.github.com")


def fetch(url: str, out: str, max_bytes: int = 100_000_000) -> int:
    """Download ``url`` to ``out``; return bytes written (0 if already present)."""
    host = urllib.parse.urlparse(url).hostname or ""
    if not any(host == h or host.endswith("." + h) for h in ALLOWED):
        raise SystemExit(f"host not allowed: {host}")
    if os.path.exists(out) and os.path.getsize(out) > 0:
        return 0
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    tmp = out + ".part"
    with requests.get(url, stream=True, timeout=60, allow_redirects=True) as r:
        r.raise_for_status()
        cl = int(r.headers.get("Content-Length") or 0)
        if cl > max_bytes:
            raise SystemExit(f"too large: {cl} bytes")
        n = 0
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                n += len(chunk)
                if n > max_bytes:
                    raise SystemExit("exceeded max_bytes while streaming")
                f.write(chunk)
    os.replace(tmp, out)
    return n


if __name__ == "__main__":
    mb = int(sys.argv[3]) if len(sys.argv) > 3 else 100_000_000
    print(fetch(sys.argv[1], sys.argv[2], mb))
