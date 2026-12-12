"""List / extract selected members of a remote zip via HTTP Range reads (no full download).

Usage:
  python -I r_zip_range.py list <url>
  python -I r_zip_range.py extract <url> <out_dir> <member_regex> [max_total_bytes]

Only hosts huggingface.co / *.hf.co are allowed. Extracted member paths are sanitised
(no absolute paths, no ``..``) and written under ``out_dir``.
"""
from __future__ import annotations

import io
import os
import re
import sys
import urllib.parse
import zipfile

import requests

ALLOWED = ("huggingface.co", "hf.co")


class HttpRangeFile(io.RawIOBase):
    """Read-only seekable file object backed by HTTP Range requests (sizes in bytes)."""

    def __init__(self, url: str) -> None:
        host = urllib.parse.urlparse(url).hostname or ""
        if not any(host == h or host.endswith("." + h) for h in ALLOWED):
            raise SystemExit(f"host not allowed: {host}")
        self.s = requests.Session()
        r = self.s.head(url, allow_redirects=True, timeout=60)
        r.raise_for_status()
        self.url = r.url
        self.size = int(r.headers["Content-Length"])
        self.pos = 0
        self.fetched = 0

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, off: int, whence: int = 0) -> int:
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        end = min(self.size, self.pos + n) - 1
        r = self.s.get(self.url, headers={"Range": f"bytes={self.pos}-{end}"}, timeout=120)
        r.raise_for_status()
        data = r.content
        self.pos += len(data)
        self.fetched += len(data)
        return data

    def readinto(self, b) -> int:  # type: ignore[override]
        d = self.read(len(b))
        b[: len(d)] = d
        return len(d)


def main() -> None:
    cmd, url = sys.argv[1], sys.argv[2]
    f = HttpRangeFile(url)
    z = zipfile.ZipFile(io.BufferedReader(f, buffer_size=1 << 16))
    if cmd == "list":
        for i in z.infolist():
            print(i.file_size, i.compress_size, i.filename)
        print("zip size", f.size, "fetched", f.fetched, file=sys.stderr)
        return
    out_dir, pat = sys.argv[3], re.compile(sys.argv[4])
    cap = int(sys.argv[5]) if len(sys.argv) > 5 else 250_000_000
    total = 0
    for i in z.infolist():
        if i.is_dir() or not pat.search(i.filename):
            continue
        parts = [p for p in i.filename.split("/") if p not in ("", ".", "..")]
        dest = os.path.join(out_dir, *parts)
        if os.path.exists(dest) and os.path.getsize(dest) == i.file_size:
            continue
        total += i.compress_size
        if total > cap:
            raise SystemExit(f"cap exceeded at {i.filename}")
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        with z.open(i) as src, open(dest + ".part", "wb") as dst:
            dst.write(src.read())
        os.replace(dest + ".part", dest)
    print("fetched bytes", f.fetched, file=sys.stderr)


if __name__ == "__main__":
    main()
