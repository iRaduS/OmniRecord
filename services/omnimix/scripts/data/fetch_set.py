#!/usr/bin/env python3
"""Resumable, bandwidth-capped fetcher for one T02 data set (demo, v1e, a1, r).

Reads ``data/manifests/<manifest>.csv`` (column contract: ``scripts/data/MANIFEST_CONTRACT.md``),
downloads each row into ``data/raw/<dir>/<id>.<ext>`` (``--test N``: ``data/raw/<dir>/_test/``),
verifies every file with ``ffprobe`` (duration > 0 s, expected streams present) and appends one
row per attempt to ``data/manifests/<set>_status.csv`` (test: ``<set>_test_status.csv``).

Bandwidth rule (T02 brief): until ``logs/downloads.log`` contains ``ALL DONE`` the total rate of
this process is capped at ``--total-rate`` bytes/s (default 4,000,000 B/s = 4 MB/s), split evenly
over the workers; the cap is re-evaluated at every item start (and every 5 s inside HTTP
streams). After ``ALL DONE`` the cap is ``--rate-after`` (0 = unlimited).

Resume: a file that already exists and passes ffprobe is skipped; HTTP downloads resume from
``.part`` files with Range requests; yt-dlp resumes its own ``.part`` files and keeps a
``--download-archive``; rows whose last status is ``unavailable`` are skipped unless
``--retry-unavailable``.

Run with the data venv: ``.venv-data/bin/python scripts/data/fetch_set.py --set v1e``.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, Optional

PROJ = Path(os.environ.get("PROJ", "/cluster/vol1/radutv/omni_records"))
MANIFESTS = PROJ / "data" / "manifests"
RAW = PROJ / "data" / "raw"
DOWNLOADS_LOG = PROJ / "logs" / "downloads.log"
VENV_BIN = PROJ / ".venv-data" / "bin"

#: set key -> (manifest file, raw sub-directory, default workers, per-item timeout in s).
#: Per-connection speeds measured in the T02 tests (0.02-0.2 MB/s for YouTube, SoundCloud, archive.org
#: and the Jamendo mirror while the weight download ran) are far below the cap, so v1e/a1 use more
#: workers; the *total* cap is unchanged. Demo: one by one (Pexels, ordinary use). R: 4 per the brief.
SETS: dict[str, tuple[str, str, int, int]] = {
    "demo": ("demo_pexels.csv", "demo", 1, 900),
    "v1e": ("v1e_edits.csv", "v1", 6, 3600),
    "a1": ("a1_music.csv", "a1", 8, 1800),
    "r": ("r_mixes.csv", "r", 4, 3 * 3600),
}
UA = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/131.0 Safari/537.36")
YTDLP_VIDEO_FMT = ("bv*[height<=720][vcodec^=avc1]+ba[ext=m4a]/bv*[height<=720]+ba/"
                   "b[height<=720]/b")
YTDLP_AUDIO_FMT = "ba[abr<=160]/ba"
STATUS_FIELDS = ["id", "status", "path", "bytes", "duration_s", "streams", "rate_cap_Bps",
                 "error", "finished_at"]
PERMANENT_PATTERNS = re.compile(
    r"Video unavailable|Private video|has been removed|account .* terminated|"
    r"HTTP Error 404|HTTP Error 410|not available in your country|members-only|"
    r"copyright claim|Sign in to confirm your age|This track was not found|"
    r"Unable to download JSON metadata: HTTP Error 404|does not exist|"
    r"no longer available|is not available", re.I)
BLOCK_PATTERNS = re.compile(r"confirm you.re not a bot|HTTP Error 429|HTTP Error 403", re.I)

log = logging.getLogger("fetch_set")
_status_lock = threading.Lock()
_archive_lock = threading.Lock()


def all_done() -> bool:
    """Return True once the model-weight batch download has logged ``ALL DONE``."""
    try:
        return "ALL DONE" in DOWNLOADS_LOG.read_text(errors="replace")
    except FileNotFoundError:
        return False


def rate_cap(total_Bps: int, workers: int, after_Bps: int) -> int:
    """Per-worker rate cap in bytes/s (0 = unlimited), following the bandwidth rule."""
    if all_done():
        return 0 if after_Bps <= 0 else max(1, after_Bps // workers)
    return max(1, total_Bps // workers)


def ffprobe(path: Path) -> tuple[float, str]:
    """Return (duration in s, stream letters ``v``/``a`` present) for a media file."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type,disposition",
         "-of", "json", str(path)], capture_output=True, text=True, timeout=120)
    if out.returncode != 0:
        raise RuntimeError(f"ffprobe rc={out.returncode}: {out.stderr.strip()[:200]}")
    info = json.loads(out.stdout or "{}")
    dur = float(info.get("format", {}).get("duration") or 0.0)
    kinds = set()
    for s in info.get("streams", []):
        if s.get("codec_type") == "audio":
            kinds.add("a")
        elif s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic"):
            kinds.add("v")
    return dur, "".join(sorted(kinds, reverse=True))


def verify(path: Path, expect: str) -> tuple[bool, float, str, str]:
    """Check duration > 0 and that every expected stream letter is present."""
    try:
        dur, streams = ffprobe(path)
    except Exception as exc:  # noqa: BLE001 - report any probe failure
        return False, 0.0, "", str(exc)
    missing = [c for c in (expect or "") if c not in streams]
    if dur <= 0:
        return False, dur, streams, "duration <= 0"
    if missing:
        return False, dur, streams, f"missing streams {''.join(missing)} (have '{streams}')"
    return True, dur, streams, ""


def find_output(outdir: Path, item_id: str) -> Optional[Path]:
    """Return the finished media file for an id (ignores partial/temp files)."""
    for p in sorted(outdir.glob(f"{item_id}.*")):
        name = p.name
        if (name.endswith((".part", ".ytdl", ".json")) or ".part" in name or ".temp." in name
                or re.search(r"\.f\d+\.", name)):
            continue
        return p
    return None


class Throttle:
    """Simple rate limiter for one stream; ``cap_fn`` gives the current cap in B/s (0 = none)."""

    def __init__(self, cap_fn: Callable[[], int]) -> None:
        self.cap_fn = cap_fn
        self.cap = cap_fn()
        self.t0 = time.monotonic()
        self.n = 0
        self.last_check = self.t0

    def consumed(self, nbytes: int) -> None:
        """Account for ``nbytes`` and sleep as needed to stay under the cap."""
        self.n += nbytes
        now = time.monotonic()
        if now - self.last_check > 5.0:
            new = self.cap_fn()
            if new != self.cap:
                self.cap, self.t0, self.n = new, now, 0
            self.last_check = now
        if self.cap > 0:
            ahead = self.n / self.cap - (now - self.t0)
            if ahead > 0:
                time.sleep(ahead)


def http_fetch(url: str, dest: Path, cap_fn: Callable[[], int], timeout_s: int,
               tar_offset: Optional[int] = None, tar_size: Optional[int] = None) -> None:
    """Download ``url`` (or a byte range of it) to ``dest`` via ``dest.part`` with resume."""
    import requests  # lazy: keeps the pure helpers importable without requests (tests)

    part =dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    headers = {"User-Agent": UA}
    if tar_offset is not None and tar_size is not None:
        if have >= tar_size:
            part.rename(dest)
            return
        headers["Range"] = f"bytes={tar_offset + have}-{tar_offset + tar_size - 1}"
    elif have:
        headers["Range"] = f"bytes={have}-"
    deadline = time.monotonic() + timeout_s
    with requests.get(url, headers=headers, stream=True, timeout=(30, 120), allow_redirects=True) as r:
        if r.status_code == 416 and have:
            part.rename(dest)
            return
        if r.status_code not in (200, 206):
            raise RuntimeError(f"HTTP {r.status_code} for {url}")
        if "Range" in headers and r.status_code == 200:
            if tar_offset is not None:
                raise RuntimeError("server ignored Range for tar member")
            have = 0  # server restarted from zero
        mode = "ab" if have and r.status_code == 206 else "wb"
        thr = Throttle(cap_fn)
        with open(part, mode) as fh:
            for chunk in r.iter_content(chunk_size=256 * 1024):
                if not chunk:
                    continue
                fh.write(chunk)
                thr.consumed(len(chunk))
                if time.monotonic() > deadline:
                    raise TimeoutError(f"item timeout {timeout_s} s (partial kept)")
    if tar_size is not None and part.stat().st_size != tar_size:
        raise RuntimeError(f"size mismatch {part.stat().st_size} != {tar_size}")
    part.rename(dest)


def _drop_from_archive(archive: Path, url: str) -> None:
    """Remove a video's line from the yt-dlp archive so a missing file is fetched again."""
    m = re.search(r"(?:v=|youtu\.be/)([A-Za-z0-9_-]{11})", url)
    if not m or not archive.exists():
        return
    with _archive_lock:
        lines = archive.read_text().splitlines()
        keep = [ln for ln in lines if not ln.endswith(" " + m.group(1))]
        if len(keep) != len(lines):
            archive.write_text("\n".join(keep) + ("\n" if keep else ""))


def ytdlp_fetch(row: dict[str, str], outdir: Path, cap: int, timeout_s: int, audio: bool,
                logfile: Path) -> None:
    """Download one item with yt-dlp (video ≤720p + audio, or audio only ≤160 kbps)."""
    archive = outdir / ".ytdlp_archive.txt"
    _drop_from_archive(archive, row["fetch_url"])
    cmd = [str(VENV_BIN / "yt-dlp"), "--no-playlist", "--no-progress", "--newline",
           "-o", str(outdir / f"{row['id']}.%(ext)s"), "--download-archive", str(archive),
           "--retries", "10", "--fragment-retries", "10", "--socket-timeout", "30",
           "--sleep-requests", "1", "--sleep-interval", "2", "--max-sleep-interval", "6",
           "--no-mtime", "--no-overwrites", "--continue"]
    if cap > 0:
        cmd += ["--limit-rate", str(cap)]
    else:  # uncapped (after ALL DONE): fetch HLS/DASH fragments 4 at a time
        cmd += ["--concurrent-fragments", "4"]
    if audio:
        cmd += ["-f", YTDLP_AUDIO_FMT]
    else:
        cmd += ["-f", YTDLP_VIDEO_FMT, "--merge-output-format", "mp4"]
    cmd.append(row["fetch_url"])
    env = dict(os.environ)
    env["PATH"] = f"{VENV_BIN}:{env.get('PATH', '')}"
    env.setdefault("XDG_CACHE_HOME", str(PROJ / "cache" / "xdg"))
    env.setdefault("DENO_DIR", str(PROJ / "cache" / "deno"))  # yt-dlp's JS runtime cache
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, env=env)
    with open(logfile, "a") as fh:
        fh.write(f"--- yt-dlp {row['id']} rc={proc.returncode}\n{proc.stdout[-2000:]}{proc.stderr[-3000:]}\n")
    if proc.returncode != 0:
        err = [ln for ln in proc.stderr.splitlines() if "ERROR" in ln] or proc.stderr.splitlines()[-1:]
        raise RuntimeError(" | ".join(err)[-400:] or f"yt-dlp rc={proc.returncode}")


def last_status(path: Path) -> dict[str, dict[str, str]]:
    """Return the latest status row per id from a status CSV."""
    out: dict[str, dict[str, str]] = {}
    if path.exists():
        with open(path, newline="") as fh:
            for r in csv.DictReader(fh):
                out[r["id"]] = r
    return out


def write_status(path: Path, row: dict[str, object]) -> None:
    """Append one status row (thread-safe)."""
    with _status_lock:
        new = not path.exists()
        with open(path, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=STATUS_FIELDS)
            if new:
                w.writeheader()
            w.writerow({k: row.get(k, "") for k in STATUS_FIELDS})


def pick_test_rows(rows: list[dict[str, str]], n: int, max_bytes: int) -> list[dict[str, str]]:
    """Deterministic test sample: round-robin over fetch methods, smallest est_bytes first."""
    def size(r: dict[str, str]) -> float:
        try:
            return float(r.get("est_bytes") or "inf")
        except ValueError:
            return float("inf")
    groups: dict[str, list[dict[str, str]]] = {}
    for r in sorted(rows, key=lambda r: (size(r), r["id"])):
        if size(r) <= max_bytes or size(r) == float("inf"):
            groups.setdefault(r["fetch_method"], []).append(r)
    picked: list[dict[str, str]] = []
    keys = sorted(groups)
    while len(picked) < n and any(groups[k] for k in keys):
        for k in keys:
            if groups[k] and len(picked) < n:
                picked.append(groups[k].pop(0))
    return picked


def process(row: dict[str, str], outdir: Path, args: argparse.Namespace, status_csv: Path,
            prev: dict[str, dict[str, str]], timeout_s: int, logfile: Path) -> str:
    """Fetch + verify one manifest row; returns the final status string."""
    iid, expect = row["id"], row.get("expect_streams", "")
    p = prev.get(iid)
    existing = find_output(outdir, iid)
    if existing is not None:
        ok, dur, streams, err = verify(existing, expect)
        if ok:
            if not (p and p["status"] == "ok" and p["path"] == str(existing.relative_to(PROJ))):
                write_status(status_csv, dict(id=iid, status="ok", path=existing.relative_to(PROJ),
                                              bytes=existing.stat().st_size, duration_s=f"{dur:.2f}",
                                              streams=streams, error="verified existing file",
                                              finished_at=dt.datetime.now().isoformat(timespec="seconds")))
            log.info("skip %s (already done)", iid)
            return "skipped_done"
        log.warning("%s exists but fails verify (%s); moving to trash and refetching", iid, err)
        trash = PROJ / "trash" / "fetch_bad"
        trash.mkdir(parents=True, exist_ok=True)
        existing.rename(trash / f"{existing.name}.{int(time.time())}")
    if p and p["status"] == "unavailable" and not args.retry_unavailable:
        log.info("skip %s (unavailable before: %s)", iid, p["error"][:120])
        return "skipped_unavailable"
    cap = rate_cap(args.total_rate, args.workers, args.rate_after)
    t0 = time.time()
    status, err = "ok", ""
    try:
        method = row["fetch_method"]
        if method in ("http", "tar_member"):
            ext = row.get("out_ext") or "bin"
            dest = outdir / f"{iid}.{ext}"
            off = int(row["tar_offset"]) if method == "tar_member" else None
            size = int(row["tar_size"]) if method == "tar_member" else None
            http_fetch(row["fetch_url"], dest, lambda: rate_cap(args.total_rate, args.workers, args.rate_after),
                       timeout_s, off, size)
        elif method in ("ytdlp_video", "ytdlp_audio"):
            ytdlp_fetch(row, outdir, cap, timeout_s, method == "ytdlp_audio", logfile)
        else:
            raise ValueError(f"unknown fetch_method {method!r}")
    except subprocess.TimeoutExpired:
        status, err = "failed", f"timeout {timeout_s} s (partial kept for resume)"
    except Exception as exc:  # noqa: BLE001 - every failure is recorded, never hidden
        err = str(exc).replace("\n", " ")[:400]
        status = ("unavailable" if PERMANENT_PATTERNS.search(err) and not BLOCK_PATTERNS.search(err)
                  else "blocked" if BLOCK_PATTERNS.search(err) else "failed")
    out = find_output(outdir, iid) if status == "ok" else None
    rec: dict[str, object] = dict(id=iid, status=status, rate_cap_Bps=cap, error=err,
                                  finished_at=dt.datetime.now().isoformat(timespec="seconds"))
    if status == "ok":
        if out is None:
            rec.update(status="failed", error="no output file after download")
        else:
            ok, dur, streams, verr = verify(out, expect)
            rec.update(path=out.relative_to(PROJ), bytes=out.stat().st_size,
                       duration_s=f"{dur:.2f}", streams=streams)
            if not ok:
                rec.update(status="verify_failed", error=verr)
    write_status(status_csv, rec)
    mb = float(rec.get("bytes") or 0) / 1e6
    log.info("%s %s %.1f MB in %.0f s cap=%s B/s %s", rec["status"], iid, mb, time.time() - t0,
             cap or "none", rec.get("error", ""))
    if args.item_pause > 0:
        time.sleep(args.item_pause)
    return str(rec["status"])


def main() -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", required=True, choices=sorted(SETS))
    ap.add_argument("--test", type=int, default=0, help="fetch only N items into data/raw/<dir>/_test/")
    ap.add_argument("--test-max-bytes", type=int, default=250_000_000,
                    help="test mode: skip items whose est_bytes exceed this (B)")
    ap.add_argument("--workers", type=int, default=0, help="parallel items (default per set)")
    ap.add_argument("--total-rate", type=int, default=4_000_000,
                    help="total cap in B/s while downloads.log lacks ALL DONE (default 4 MB/s)")
    ap.add_argument("--rate-after", type=int, default=0, help="total cap after ALL DONE (0 = none)")
    ap.add_argument("--item-pause", type=float, default=-1.0, help="pause after each item (s)")
    ap.add_argument("--retry-unavailable", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="only the first N manifest rows")
    args = ap.parse_args()

    manifest, sub, def_workers, timeout_s = SETS[args.set]
    args.workers = args.workers or def_workers
    if args.item_pause < 0:
        args.item_pause = 3.0 if args.set == "demo" else 0.0
    tag = f"{args.set}_test" if args.test else args.set
    outdir = RAW / sub / ("_test" if args.test else "")
    outdir.mkdir(parents=True, exist_ok=True)
    (PROJ / "logs").mkdir(exist_ok=True)
    logfile = PROJ / "logs" / f"fetch_{tag}.log"
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(logfile), logging.StreamHandler(sys.stdout)])
    mpath = MANIFESTS / manifest
    if not mpath.exists():
        log.error("manifest missing: %s", mpath)
        return 2
    with open(mpath, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if args.limit:
        rows = rows[: args.limit]
    if args.test:
        rows = pick_test_rows(rows, args.test, args.test_max_bytes)
    status_csv = MANIFESTS / f"{tag}_status.csv"
    prev = last_status(status_csv)
    log.info("set=%s rows=%d workers=%d outdir=%s all_done=%s cap/worker=%s B/s", args.set, len(rows),
             args.workers, outdir, all_done(), rate_cap(args.total_rate, args.workers, args.rate_after) or "none")
    counts: dict[str, int] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(process, r, outdir, args, status_csv, prev, timeout_s, logfile) for r in rows]
        for f in as_completed(futs):
            try:
                s = f.result()
            except Exception as exc:  # noqa: BLE001
                log.error("worker crashed: %s", exc)
                s = "crashed"
            counts[s] = counts.get(s, 0) + 1
    final = last_status(status_csv)
    ids = {r["id"] for r in rows}
    ok = [final[i] for i in ids if i in final and final[i]["status"] == "ok"]
    nbytes = sum(int(r["bytes"] or 0) for r in ok)
    hours = sum(float(r["duration_s"] or 0) for r in ok) / 3600
    summary = dict(set=args.set, test=bool(args.test), items=len(rows), this_run=counts,
                   ok_total=len(ok), ok_bytes=nbytes, ok_hours=round(hours, 3),
                   by_status={s: sum(1 for i in ids if final.get(i, {}).get("status") == s)
                              for s in ("ok", "failed", "unavailable", "blocked", "verify_failed")},
                   finished_at=dt.datetime.now().isoformat(timespec="seconds"))
    (MANIFESTS / f"{tag}_summary.json").write_text(json.dumps(summary, indent=2))
    log.info("SUMMARY %s", json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
