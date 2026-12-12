#!/usr/bin/env python3
"""Index a remote (ustar/GNU/pax) tar via HTTP Range requests without downloading it.

For every regular-file member, records the byte ``offset`` of its data and its ``size``
(bytes) so a fetcher can read exactly ``bytes=offset-(offset+size-1)``.
Header layout: 512-byte block; name [0:100], size octal [124:136] (or GNU base-256 when
the high bit of byte 124 is set), typeflag [156], ustar prefix [345:500]. The next header
is at ``hdr + 512 + ceil(size/512)*512``. GNU ``L`` (long name) and pax ``x`` (``path=``)
headers override the name of the following member; pax ``g`` headers are skipped.

Usage::

    python -I scripts/data/index_jamendo_tar.py <tar_url> <out.json>
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Any

import requests

UA = {"User-Agent": "omnimix-t02-metadata/0.1 (tar index)"}
BLOCK = 512


def _range(sess: requests.Session, url: str, start: int, length: int, retries: int = 5) -> bytes:
    """Return ``length`` bytes at ``start`` via an HTTP Range GET (must answer 206)."""
    last: Exception | None = None
    for attempt in range(retries):
        try:
            r = sess.get(url, headers={**UA, "Range": f"bytes={start}-{start + length - 1}"}, timeout=60)
            if r.status_code != 206:
                raise RuntimeError(f"expected 206, got {r.status_code}")
            return r.content
        except Exception as e:  # noqa: BLE001 - retried
            last = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"range read failed {url} @{start}: {last}")


def _size(field: bytes) -> int:
    """Decode the tar size field (octal ASCII or GNU base-256)."""
    if field[0] & 0x80:
        v = int.from_bytes(field[1:], "big")
        return v
    s = field.rstrip(b"\0 ").strip()
    return int(s, 8) if s else 0


def _cstr(b: bytes) -> str:
    """NUL-terminated bytes -> str (utf-8, lossless fallback)."""
    return b.split(b"\0", 1)[0].decode("utf-8", "surrogateescape")


def _pax_path(data: bytes) -> str | None:
    """Extract ``path`` from pax extended-header records (``"<len> key=value\\n"``)."""
    i = 0
    path = None
    while i < len(data):
        sp = data.find(b" ", i)
        if sp < 0:
            break
        try:
            n = int(data[i:sp])
        except ValueError:
            break
        rec = data[sp + 1:i + n - 1]
        k, _, v = rec.partition(b"=")
        if k == b"path":
            path = v.decode("utf-8", "surrogateescape")
        i += n
    return path


def index_tar(url: str, max_members: int = 1_000_000) -> dict[str, Any]:
    """Walk the tar at ``url`` with Range reads; return {url, tar_bytes, members{name: {offset,size}}}."""
    sess = requests.Session()
    h = sess.head(url, headers=UA, timeout=60, allow_redirects=True)
    h.raise_for_status()
    total = int(h.headers["Content-Length"])
    if h.headers.get("Accept-Ranges", "").lower() != "bytes":
        raise RuntimeError("server does not advertise Range support")
    members: dict[str, dict[str, int]] = {}
    pos = 0
    pending_name: str | None = None
    n_req = 0
    while pos + BLOCK <= total and len(members) < max_members:
        hdr = _range(sess, url, pos, BLOCK)
        n_req += 1
        if hdr == b"\0" * BLOCK:
            break
        name = _cstr(hdr[0:100])
        size = _size(hdr[124:136])
        typ = hdr[156:157]
        if hdr[257:262] == b"ustar":
            prefix = _cstr(hdr[345:500])
            if prefix and hdr[257:263] == b"ustar\0":  # POSIX ustar only (GNU uses this area otherwise)
                name = prefix + "/" + name
        data_off = pos + BLOCK
        padded = (size + BLOCK - 1) // BLOCK * BLOCK
        if typ in (b"L", b"x"):
            blob = _range(sess, url, data_off, size)
            n_req += 1
            pending_name = _cstr(blob) if typ == b"L" else (_pax_path(blob) or pending_name)
        elif typ in (b"0", b"\0", b"7"):
            if pending_name:
                name = pending_name
            pending_name = None
            members[name] = {"offset": data_off, "size": size}
        else:  # dirs, links, pax global 'g', ...
            pending_name = None
        pos = data_off + padded
    return {"url": url, "tar_bytes": total, "n_requests": n_req, "complete": pos + BLOCK > total
            or hdr == b"\0" * BLOCK, "members": members}


def main() -> None:
    """CLI: index ``argv[1]`` and write JSON to ``argv[2]``."""
    url, out = sys.argv[1], sys.argv[2]
    idx = index_tar(url)
    tmp = out + ".part"
    with open(tmp, "w") as f:
        json.dump(idx, f)
    os.replace(tmp, out)
    print(json.dumps({k: v for k, v in idx.items() if k != "members"} | {"n_members": len(idx["members"])}))


if __name__ == "__main__":
    main()
