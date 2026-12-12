#!/usr/bin/env python3
"""Build the V1/E festival-footage manifest ``data/manifests/v1e_edits.csv`` (T02).

Metadata only: runs ``yt-dlp --flat-playlist -j "ytsearchN:<query>"`` per query, caches the
raw search results as JSONL under ``data/raw/v1/meta/search_<slug>.jsonl`` (reruns are offline
unless ``--refresh``), filters to short edited festival/concert videos, dedupes by video id,
caps items per channel, and writes a 90/10 train/val split following
``scripts/data/MANIFEST_CONTRACT.md``. No media is downloaded here.

All URLs are built from video ids returned by YouTube search responses (never guessed).
Tier is ``T1`` (research-only, user-approved link fetch; CLAUDE.md rule 8).

Units: durations in seconds, sizes in bytes.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

PROJ = Path("/cluster/vol1/radutv/omni_records")
YTDLP = PROJ / ".venv-data" / "bin" / "yt-dlp"
META_DIR = PROJ / "data" / "raw" / "v1" / "meta"
OUT_CSV = PROJ / "data" / "manifests" / "v1e_edits.csv"

SEED = "omnimix-t02"  # fixed salt for the deterministic split / ordering
SEARCH_N = 100
SEARCH_TIMEOUT_S = 180
MIN_DUR_S = 60.0
MAX_DUR_S = 480.0
# 720p H.264 ~1.25 Mbit/s video + ~0.13 Mbit/s audio = 1.38 Mbit/s -> bytes/s
EST_BITRATE_BPS = 1.38e6

LICENCE = "YouTube Standard License (copyrighted; research-only, user-approved link fetch)"
LICENCE_URL = "https://www.youtube.com/t/terms"

BASE_QUERIES: list[str] = [
    "festival aftermovie 2025",
    "official aftermovie edm festival",
    "music festival aftermovie 4k",
    "techno festival aftermovie",
    "concert aftermovie",
    "drone festival aftermovie",
    "edm festival aftermovie 2024",
    "house music festival aftermovie",
    "trance festival aftermovie",
    "open air festival aftermovie",
    "club night aftermovie",
    "rave aftermovie",
    "festival aftermovie 2023",
]
# Used only if fewer than --target-min items survive the base queries.
EXTRA_QUERIES: list[str] = [
    "festival aftermovie 2022",
    "festival aftermovie 2019",
    "festival aftermovie 2026",
    "festival aftermovie 2021",
    "hardstyle festival aftermovie",
    "drum and bass festival aftermovie",
    "psytrance festival aftermovie",
    "rock festival aftermovie",
    "hip hop festival aftermovie",
    "summer festival recap video",
    "festival highlights video official",
    "boat party aftermovie",
    "beach festival aftermovie",
    "electronic music festival recap",
]

CONTRACT_COLS: list[str] = [
    "id", "url", "licence", "licence_url", "tier", "split", "fetch_method", "fetch_url",
    "out_ext", "expect_streams", "duration_s", "est_bytes", "tar_offset", "tar_size",
]
EXTRA_COLS: list[str] = ["title", "channel", "channel_id", "query", "view_count"]

KEEP_FIELDS = ("id", "title", "duration", "channel", "channel_id", "uploader",
               "view_count", "live_status", "url")

VID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
NEG_RE = re.compile(
    r"reaction|react(s|ing)? to|tutorial|how to|vlog|review|lyric|full set|live set|"
    r"dj set|full concert|full show|podcast|#shorts|\bshorts\b|karaoke|lesson|unboxing|"
    r"gameplay|minecraft|fortnite|roblox|gta\b|interview|documentary|\bmix\b|megamix|"
    r"livestream|live stream|\bstream\b",
    re.IGNORECASE,
)
STRONG_RE = re.compile(r"after\s?-?movie|recap|highlights?", re.IGNORECASE)
WEAK_RE = re.compile(r"festival|concert|open\s?air|rave|fest\b|club night|party", re.IGNORECASE)
TRAILER_RE = re.compile(r"trailer|teaser|line-?up announce", re.IGNORECASE)


def slugify(q: str) -> str:
    """Return a filesystem-safe slug for a query string."""
    return re.sub(r"[^a-z0-9]+", "_", q.lower()).strip("_")


def run_search(query: str, refresh: bool, n: int = SEARCH_N) -> tuple[str, list[dict[str, Any]], str]:
    """Run (or load cached) a yt-dlp flat search; return (query, entries, status).

    Cached JSONL at ``META_DIR/search_<slug>.jsonl`` holds a slim subset of each entry.
    """
    path = META_DIR / f"search_{slugify(query)}.jsonl"
    if path.exists() and not refresh:
        with path.open() as f:
            return query, [json.loads(line) for line in f if line.strip()], "cache"
    cmd = [str(YTDLP), "--flat-playlist", "-j", "--no-warnings", "--ignore-errors",
           f"ytsearch{n}:{query}"]
    env = dict(os.environ)
    env.setdefault("XDG_CACHE_HOME", str(PROJ / "cache" / "xdg"))
    env.setdefault("TMPDIR", str(PROJ / "tmp"))
    t0 = time.time()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=SEARCH_TIMEOUT_S,
                              env=env, cwd=str(PROJ / "tmp"))
        stdout = proc.stdout
        status = f"rc={proc.returncode}"
    except subprocess.TimeoutExpired as e:
        stdout = (e.stdout.decode() if isinstance(e.stdout, bytes) else e.stdout) or ""
        status = "timeout"
    entries: list[dict[str, Any]] = []
    for line in stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        entries.append({k: d.get(k) for k in KEEP_FIELDS})
    status += f" n={len(entries)} t={time.time() - t0:.0f}s"
    if entries and status.startswith("rc=0"):  # cache only complete, successful results
        tmp = path.with_suffix(".jsonl.part")
        with tmp.open("w") as f:
            for e in entries:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        tmp.replace(path)
    return query, entries, status


def hkey(vid: str) -> str:
    """Deterministic, seeded ordering key for a video id."""
    return hashlib.sha1((vid + SEED).encode()).hexdigest()


def score_title(title: str) -> int | None:
    """Return a preference score for a title, or None if it should be dropped."""
    if NEG_RE.search(title):
        return None
    strong = bool(STRONG_RE.search(title))
    weak = bool(WEAK_RE.search(title))
    if TRAILER_RE.search(title) and not strong:
        return None
    if not (strong or weak):
        return None
    return 2 * int(strong) + int(weak)


def select(results: list[tuple[str, list[dict[str, Any]]]], max_per_channel: int,
           target_max: int) -> tuple[list[dict[str, Any]], Counter[str]]:
    """Filter, dedupe, score and channel-cap candidates; return selected rows + drop reasons."""
    drops: Counter[str] = Counter()
    cands: dict[str, dict[str, Any]] = {}
    for query, entries in results:
        for e in entries:
            vid = e.get("id") or ""
            if not VID_RE.match(vid):
                drops["bad_id"] += 1
                continue
            if vid in cands:
                drops["dup"] += 1
                continue
            dur = e.get("duration")
            if dur is None:
                drops["no_duration"] += 1
                continue
            if e.get("live_status") in ("is_live", "is_upcoming", "was_live", "post_live"):
                drops["live"] += 1
                continue
            if "/shorts/" in (e.get("url") or ""):
                drops["shorts"] += 1
                continue
            if not (MIN_DUR_S <= float(dur) <= MAX_DUR_S):
                drops["duration_range"] += 1
                continue
            s = score_title(e.get("title") or "")
            if s is None:
                drops["title_filter"] += 1
                continue
            cands[vid] = {**e, "score": s, "query": query}
    ordered = sorted(cands.values(), key=lambda r: (-r["score"], hkey(r["id"])))
    per_ch: Counter[str] = Counter()
    out: list[dict[str, Any]] = []
    for r in ordered:
        ch = r.get("channel_id") or r.get("channel") or r.get("uploader") or "?"
        if per_ch[ch] >= max_per_channel:
            drops["channel_cap"] += 1
            continue
        if len(out) >= target_max:
            drops["over_target_max"] += 1
            continue
        per_ch[ch] += 1
        out.append(r)
    return out, drops


def write_manifest(rows: list[dict[str, Any]], path: Path, val_frac: float) -> dict[str, int]:
    """Assign splits (first val_frac of seeded-hash order -> val) and write the CSV."""
    order = sorted(rows, key=lambda r: hkey(r["id"]))
    n_val = round(len(order) * val_frac)
    split = {r["id"]: ("val" if i < n_val else "train") for i, r in enumerate(order)}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.part")
    counts: Counter[str] = Counter()
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, quoting=csv.QUOTE_MINIMAL)
        w.writerow(CONTRACT_COLS + EXTRA_COLS)
        for r in order:
            vid = r["id"]
            url = f"https://www.youtube.com/watch?v={vid}"
            dur = float(r["duration"])
            counts[split[vid]] += 1
            w.writerow([
                f"yt_{vid}", url, LICENCE, LICENCE_URL, "T1", split[vid], "ytdlp_video", url,
                "", "va", f"{dur:g}", int(dur * EST_BITRATE_BPS / 8), "", "",
                r.get("title") or "", r.get("channel") or r.get("uploader") or "",
                r.get("channel_id") or "", r["query"],
                "" if r.get("view_count") is None else int(r["view_count"]),
            ])
    tmp.replace(path)
    return dict(counts)


def main() -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--refresh", action="store_true", help="re-query YouTube, ignore cache")
    ap.add_argument("--workers", type=int, default=4, help="parallel searches")
    ap.add_argument("--max-per-channel", type=int, default=12)
    ap.add_argument("--target-min", type=int, default=300)
    ap.add_argument("--target-max", type=int, default=400)
    ap.add_argument("--val-frac", type=float, default=0.10)
    ap.add_argument("--out", type=Path, default=OUT_CSV)
    args = ap.parse_args()
    META_DIR.mkdir(parents=True, exist_ok=True)
    (PROJ / "tmp").mkdir(exist_ok=True)

    results: list[tuple[str, list[dict[str, Any]]]] = []

    def run_batch(qs: list[str]) -> None:
        with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {q: ex.submit(run_search, q, args.refresh) for q in qs}
            for q in qs:  # keep query order deterministic
                q_, entries, status = futs[q].result()
                print(f"[search] {q!r}: {status}", file=sys.stderr)
                results.append((q_, entries))

    run_batch(BASE_QUERIES)
    rows, drops = select(results, args.max_per_channel, args.target_max)
    extra = list(EXTRA_QUERIES)
    while len(rows) < args.target_min and extra:
        batch, extra = extra[: args.workers], extra[args.workers:]
        run_batch(batch)
        rows, drops = select(results, args.max_per_channel, args.target_max)
    used = [q for q, _ in results]

    counts = write_manifest(rows, args.out, args.val_frac)
    durs = [float(r["duration"]) for r in rows]
    chans = Counter(r.get("channel_id") or r.get("channel") for r in rows)
    stats = {
        "n_rows": len(rows), "splits": counts, "queries_used": used,
        "n_queries": len(used), "raw_entries": sum(len(e) for _, e in results),
        "drops": dict(drops), "n_channels": len(chans),
        "max_per_channel_actual": max(chans.values()) if chans else 0,
        "duration_s": {"sum": sum(durs), "hours": sum(durs) / 3600,
                       "min": min(durs) if durs else None, "median": statistics.median(durs) if durs else None,
                       "max": max(durs) if durs else None},
        "est_bytes_total": sum(int(d * EST_BITRATE_BPS / 8) for d in durs),
        "score_counts": dict(Counter(r["score"] for r in rows)),
        "out": str(args.out),
    }
    stats_path = META_DIR / "v1e_build_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
    return 0 if len(rows) >= args.target_min else 2


if __name__ == "__main__":
    sys.exit(main())
