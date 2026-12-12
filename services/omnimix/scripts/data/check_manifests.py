#!/usr/bin/env python3
"""Check the four T02 manifests (D1 fields, D4 split disjointness) and summarise them.

Writes ``results/T02_data/metrics.json`` (manifest stats, size/time estimates) and, with
``--status``, ``results/T02_data/status[_test].json`` (download status per set).
Exit code 1 if a D1 or D4 check fails. Stdlib only, so it runs in any project venv.

Units: bytes (B), durations in seconds (s) / hours (h); MB = 1e6 B.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

PROJ = Path(os.environ.get("PROJ", "/cluster/vol1/radutv/omni_records"))
MANIFESTS = PROJ / "data" / "manifests"
OUT = PROJ / "results" / "T02_data"
SETS = {"demo": "demo_pexels.csv", "v1e": "v1e_edits.csv", "a1": "a1_music.csv", "r": "r_mixes.csv"}
REQUIRED = ["id", "url", "licence", "tier", "split", "fetch_method", "fetch_url"]
TIERS = {"T0", "T1", "T2"}
SPLITS = {"train", "val", "demo_test"}
METHODS = {"http", "ytdlp_video", "ytdlp_audio", "tar_member"}
RATES_MBps = (4.0, 10.0)


def load(path: Path) -> list[dict[str, str]]:
    """Read a manifest CSV into a list of dicts."""
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def norm_text(s: str) -> str:
    """Lower-case, accent-free, alphanumeric-only form of a string (for artist/title matching)."""
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def item_keys(set_name: str, row: dict[str, str]) -> set[str]:
    """Identity keys of a media item: platform ids, normalised URLs and artist+title."""
    keys: set[str] = set()
    cols = ["url", "fetch_url"]
    if row.get("fetch_method") == "tar_member":  # many members share one tar URL
        cols = ["url"]
        keys.add(f"tar:{row.get('fetch_url', '').lower()}@{row.get('tar_offset', '')}")
    for col in cols:
        u = (row.get(col) or "").strip().lower()
        if not u:
            continue
        u = re.sub(r"^https?://(www\.|m\.)?", "", u).rstrip("/")
        keys.add("url:" + u)
        m = re.search(r"(?:v=|youtu\.be/|shorts/)([a-z0-9_-]{11})", u)
        if m:
            keys.add("yt:" + m.group(1))
        m = re.search(r"pexels\.com/(?:download/)?video/(?:[^/]*-)?(\d+)", u)
        if m:
            keys.add("pexels:" + m.group(1))
    if set_name == "a1" and row.get("artist") and row.get("title"):
        keys.add("track:" + norm_text(row["artist"]) + "|" + norm_text(row["title"]))
    return keys


def check_fields(set_name: str, rows: list[dict[str, str]]) -> list[str]:
    """D1: every row has id/url/licence/tier/split/fetch fields with valid values; ids unique."""
    errs: list[str] = []
    ids = Counter(r.get("id", "") for r in rows)
    errs += [f"{set_name}: duplicate id {i} x{n}" for i, n in ids.items() if n > 1]
    for r in rows:
        miss = [c for c in REQUIRED if not (r.get(c) or "").strip()]
        if miss:
            errs.append(f"{set_name}:{r.get('id')}: empty {miss}")
        if r.get("tier") not in TIERS:
            errs.append(f"{set_name}:{r.get('id')}: bad tier {r.get('tier')!r}")
        if r.get("split") not in SPLITS:
            errs.append(f"{set_name}:{r.get('id')}: bad split {r.get('split')!r}")
        if r.get("fetch_method") not in METHODS:
            errs.append(f"{set_name}:{r.get('id')}: bad fetch_method {r.get('fetch_method')!r}")
        if r.get("fetch_method") == "tar_member" and not (r.get("tar_offset") and r.get("tar_size")):
            errs.append(f"{set_name}:{r.get('id')}: tar_member without offset/size")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", r.get("id", "")):
            errs.append(f"{set_name}:{r.get('id')}: id not filesystem-safe")
    return errs


def check_disjoint(all_rows: dict[str, list[dict[str, str]]]) -> tuple[list[str], dict[str, int]]:
    """D4: demo_test items share no identity key with any train/val item (across all sets);
    train and val share no item within a set (split by source video / mix / track)."""
    errs: list[str] = []
    held: dict[str, str] = {}
    train: dict[str, str] = {}
    per_set_split: dict[tuple[str, str], dict[str, str]] = defaultdict(dict)
    for s, rows in all_rows.items():
        for r in rows:
            for k in item_keys(s, r):
                tgt = held if r["split"] == "demo_test" else train
                tgt[k] = f"{s}:{r['id']}"
                per_set_split[(s, r["split"])][k] = r["id"]
    for k in sorted(set(held) & set(train)):
        errs.append(f"demo_test {held[k]} overlaps train/val {train[k]} on {k}")
    for s in all_rows:
        tr, va = per_set_split.get((s, "train"), {}), per_set_split.get((s, "val"), {})
        for k in sorted(set(tr) & set(va)):
            errs.append(f"{s}: train {tr[k]} and val {va[k]} share {k}")
    stats = {"demo_test_keys": len(held), "train_val_keys": len(train)}
    return errs, stats


def fnum(x: str | None) -> float:
    """Parse a float, empty/invalid -> 0.0."""
    try:
        return float(x) if x not in (None, "") else 0.0
    except ValueError:
        return 0.0


def summarise(set_name: str, rows: list[dict[str, str]]) -> dict[str, object]:
    """Counts per split/tier/licence/method, durations (h) and expected bytes per set."""
    est = sum(fnum(r.get("est_bytes")) for r in rows)
    dur = sum(fnum(r.get("duration_s")) for r in rows)
    lic = Counter(re.sub(r"\s+", " ", r.get("licence", ""))[:90] for r in rows)
    out: dict[str, object] = {
        "rows": len(rows),
        "by_split": dict(Counter(r["split"] for r in rows)),
        "by_tier": dict(Counter(r["tier"] for r in rows)),
        "by_tier_split": dict(Counter(f"{r['tier']}/{r['split']}" for r in rows)),
        "by_fetch_method": dict(Counter(r["fetch_method"] for r in rows)),
        "licences": dict(lic.most_common(25)),
        "duration_h": round(dur / 3600, 3),
        "rows_missing_duration": sum(1 for r in rows if fnum(r.get("duration_s")) <= 0),
        "est_GB": round(est / 1e9, 3),
        "rows_missing_est_bytes": sum(1 for r in rows if fnum(r.get("est_bytes")) <= 0),
    }
    for rate in RATES_MBps:
        out[f"est_hours_at_{int(rate)}MBps"] = round(est / (rate * 1e6) / 3600, 3)
    if set_name == "a1":
        out["by_source"] = dict(Counter(r.get("source", "") for r in rows))
        out["licence_flags"] = dict(Counter(r.get("licence_flag", "") for r in rows))
    if set_name == "r":
        out["by_platform"] = dict(Counter(r.get("platform", "") for r in rows))
        out["by_source_dataset"] = dict(Counter(r.get("source_dataset", "") for r in rows))
    if set_name == "demo":
        out["by_scene"] = dict(Counter(r.get("scene", "") for r in rows))
    return out


def status_summary(test: bool) -> dict[str, object]:
    """Latest status per id for each set's status CSV (full or test)."""
    res: dict[str, object] = {}
    for s in SETS:
        p = MANIFESTS / f"{s}{'_test' if test else ''}_status.csv"
        if not p.exists():
            continue
        last: dict[str, dict[str, str]] = {}
        for r in load(p):
            last[r["id"]] = r
        ok = [r for r in last.values() if r["status"] == "ok"]
        res[s] = {
            "items": len(last),
            "by_status": dict(Counter(r["status"] for r in last.values())),
            "ok_bytes": int(sum(fnum(r["bytes"]) for r in ok)),
            "ok_hours": round(sum(fnum(r["duration_s"]) for r in ok) / 3600, 3),
            "errors": {r["id"]: r["error"][:200] for r in last.values() if r["status"] != "ok"},
        }
    return res


def write_provenance() -> None:
    """Record git HEAD, tool versions and manifest checksums in ``results/T02_data/provenance.json``."""
    import datetime
    import hashlib
    import subprocess

    def run(cmd: list[str]) -> str:
        try:
            return subprocess.run(cmd, capture_output=True, text=True, timeout=60, cwd=PROJ).stdout.strip()
        except Exception as exc:  # noqa: BLE001
            return f"unavailable: {exc}"

    files = sorted(MANIFESTS.glob("*.csv")) + sorted(MANIFESTS.glob("*.json"))
    prov = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "git_head": run(["git", "rev-parse", "HEAD"]),
        "yt_dlp_version": run([str(PROJ / ".venv-data" / "bin" / "yt-dlp"), "--version"]),
        "ffprobe_version": run(["ffprobe", "-version"]).splitlines()[0] if run(["ffprobe", "-version"]) else "",
        "manifest_sha256": {str(p.relative_to(PROJ)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        "sources": {
            "demo": "docs/pexels_festival_candidates.csv (hf:jovianzm/Pexels-400k@daf96e08), hand-picked",
            "v1e": "YouTube ytsearch100 queries, cache data/raw/v1/meta/search_*.jsonl",
            "a1": "github MTG/mtg-jamendo-dataset metadata + cdn.freesound.org tars; archive.org netlabels",
            "r": "hf:taejunkim/raveform (zip, range-read) + github mir-aidj/djmix-dataset",
        },
    }
    (OUT / "provenance.json").write_text(json.dumps(prov, indent=2))


def main(argv: Iterable[str] | None = None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--status", action="store_true", help="also summarise status CSVs")
    ap.add_argument("--test", action="store_true", help="with --status: use *_test_status.csv")
    args = ap.parse_args(list(argv) if argv is not None else None)
    all_rows: dict[str, list[dict[str, str]]] = {}
    errs: list[str] = []
    for s, f in SETS.items():
        p = MANIFESTS / f
        if p.exists():
            all_rows[s] = load(p)
        else:
            errs.append(f"missing manifest {p.relative_to(PROJ)}")
    for s, rows in all_rows.items():
        errs += check_fields(s, rows)
    d1_ok = not errs
    d4_errs, d4_stats = check_disjoint(all_rows)
    sets = {s: summarise(s, rows) for s, rows in all_rows.items()}
    # calibrate size estimates with the bytes/s of media actually seen in the test downloads
    test_st = status_summary(True)
    for s, v in sets.items():
        st = test_st.get(s)
        if not st or not st["ok_hours"]:
            continue
        Bps = st["ok_bytes"] / (st["ok_hours"] * 3600)
        rows = all_rows[s]
        known = sum(fnum(r.get("duration_s")) for r in rows)
        # a1 rows carry exact sizes (tar index / archive.org metadata); the other sets' est_bytes
        # are bitrate guesses, so rescale them with the measured bytes per second of media
        cal = sum(fnum(r.get("duration_s")) * Bps if fnum(r.get("duration_s")) > 0 and s != "a1"
                  else fnum(r.get("est_bytes")) for r in rows)
        v["test_media_Bps"] = round(Bps, 1)
        v["calibrated_GB"] = round(cal / 1e9, 3)
        v["calibration_note"] = (f"{st['by_status'].get('ok', 0)} test files: {Bps * 8 / 1e3:.0f} kbit/s; "
                                 f"rows without duration keep est_bytes; known duration {known / 3600:.1f} h")
        for rate in RATES_MBps:
            v[f"calibrated_hours_at_{int(rate)}MBps"] = round(cal / (rate * 1e6) / 3600, 3)
    total_est = sum(float(v["est_GB"]) for v in sets.values())
    total_cal = sum(float(v.get("calibrated_GB", v["est_GB"])) for v in sets.values())
    metrics = {
        "sets": sets,
        "total_est_GB": round(total_est, 3),
        **{f"total_est_hours_at_{int(r)}MBps": round(total_est * 1e9 / (r * 1e6) / 3600, 3) for r in RATES_MBps},
        "total_calibrated_GB": round(total_cal, 3),
        **{f"total_calibrated_hours_at_{int(r)}MBps": round(total_cal * 1e9 / (r * 1e6) / 3600, 3)
           for r in RATES_MBps},
        "D1_ok": d1_ok, "D1_errors": errs[:50], "D1_error_count": len(errs),
        "D4_ok": not d4_errs, "D4_errors": d4_errs[:50], "D4_error_count": len(d4_errs), "D4_stats": d4_stats,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    write_provenance()
    print(json.dumps({k: v for k, v in metrics.items() if k != "sets"}, indent=1))
    for s, v in sets.items():
        print(f"{s}: rows={v['rows']} splits={v['by_split']} tiers={v['by_tier']} "
              f"dur={v['duration_h']} h est={v['est_GB']} GB")
    if args.status:
        st = status_summary(args.test)
        (OUT / f"status{'_test' if args.test else ''}.json").write_text(json.dumps(st, indent=2))
        for s, v in st.items():
            print(f"status {s}: {v['by_status']} ok={v['ok_bytes'] / 1e6:.1f} MB {v['ok_hours']} h")
    return 0 if (d1_ok and not d4_errs) else 1


if __name__ == "__main__":
    sys.exit(main())
