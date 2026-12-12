"""Build ``data/manifests/r_mixes.csv``: real DJ mixes (T1) from Raveform + DJ Mix Dataset.

Metadata only; no audio is downloaded here. Inputs (untrusted, read as data only):

* ``data/raw/r/meta/raveform/raveform/mixes.jsonl``  (Raveform, CC BY 4.0 annotations;
  one JSON object per mix: id, audio_url, duration [s], tracklist, num_* counts)
* ``data/raw/r/meta/raveform/raveform/alignments/<mix>.align.jsonl`` (optional, per mix;
  one row per aligned track: mixin/mixout times [s], beats, match_rate, DTW warping path)
* ``data/raw/r/meta/djmix/djmix-dataset.json`` (DJ Mix Dataset, GitHub mir-aidj/djmix-dataset,
  no licence file -> annotations "unverified"; same mix ids as Raveform, no duration)

Selection (deterministic):
* platform must be youtube / soundcloud / mixcloud (``html_audio`` links are skipped: not a
  yt-dlp-resolvable platform page).
* 20 min <= duration <= 4 h when duration is known (Raveform). For DJ-mix-only mixes the
  duration is unknown; a lower bound from the last tracklist cue ``[MM]`` must be >= 20 min.
* Duplicates across sources (same mix id or same audio URL) keep the Raveform record.
* completeness in [0, 1] (see :func:`completeness`); top ``--n`` by completeness, at most
  ``--max-djmix`` rows from DJ-mix-only mixes; ties broken by id.

Usage::

    python -I scripts/data/build_r_manifest.py --proj /cluster/vol1/radutv/omni_records \
        [--n 300] [--max-djmix 150] [--emit-candidates K OUT.txt]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from typing import Optional

RF_REL = "data/raw/r/meta/raveform/raveform"
DJ_REL = "data/raw/r/meta/djmix/djmix-dataset.json"
MIN_DUR_S = 20 * 60.0
MAX_DUR_S = 4 * 3600.0
BYTES_PER_S = 128000 / 8  # 128 kbit/s audio estimate
LIC_RF = "CC BY 4.0 (Raveform)"
LIC_DJ = "unverified (djmix)"
CUE_RE = re.compile(r"^\s*\[(?:(\d+):)?(\d+)(?::(\d+))?\]")

COLUMNS = [
    "id", "url", "licence", "licence_url", "tier", "split", "fetch_method", "fetch_url",
    "out_ext", "expect_streams", "duration_s", "est_bytes", "tar_offset", "tar_size",
    "platform", "source_dataset", "mix_title", "n_tracks", "n_aligned", "completeness",
    "tracklist_ref", "alignment_ref", "n_timestamps", "n_identified", "n_transitions",
    "mean_match_rate", "duration_lb_s",
]


@dataclass
class Mix:
    """One candidate mix. Times in seconds."""

    mix_id: str
    source: str  # raveform | djmix
    title: str
    audio_url: str
    audio_source: str
    duration_s: Optional[float]
    n_total: int
    n_identified: int
    n_timestamps: int
    n_transitions: int
    tracklist_ref: str
    duration_lb_s: Optional[float] = None
    n_aligned: Optional[int] = None
    mean_match_rate: Optional[float] = None
    alignment_ref: str = ""
    extra: dict = field(default_factory=dict)


def platform_of(url: str, audio_source: str) -> str:
    """Map an audio URL to youtube|soundcloud|mixcloud|other."""
    u = url.lower()
    if "youtube.com" in u or "youtu.be" in u:
        return "youtube"
    if "soundcloud.com" in u:
        return "soundcloud"
    if "mixcloud.com" in u:
        return "mixcloud"
    return "other"


def cue_lower_bound_s(tracklist: list[dict]) -> Optional[float]:
    """Last ``[MM]`` / ``[H:MM:SS]`` cue in the tracklist titles, in seconds (or None)."""
    best: Optional[float] = None
    for t in tracklist:
        m = CUE_RE.match(str(t.get("title") or ""))
        if not m:
            continue
        a, b, c = m.groups()
        if a is None and c is None:
            s = int(b) * 60.0  # "[MM]" minutes
        elif c is None:
            s = int(a) * 60.0 + int(b)  # "[M:SS]"
        else:
            s = int(a) * 3600.0 + int(b) * 60.0 + int(c)
        best = s if best is None else max(best, s)
    return best


def completeness(m: Mix) -> float:
    """Score in [0, 1]: 0.3*frac timestamps + 0.3*frac identified + 0.4*frac aligned.

    frac aligned uses the number of Raveform alignment rows / n_total when the alignment
    file is available locally, else num_available_transitions / (n_total - 1).
    """
    n = max(m.n_total, 1)
    f_ts = min(m.n_timestamps / n, 1.0)
    f_id = min(m.n_identified / n, 1.0)
    if m.n_aligned is not None:
        f_al = min(m.n_aligned / n, 1.0)
    else:
        f_al = min(m.n_transitions / max(n - 1, 1), 1.0)
    return round(0.3 * f_ts + 0.3 * f_id + 0.4 * f_al, 6)


def split_of(row_id: str) -> str:
    """Deterministic 90/10 train/val split from sha1(id)."""
    return "val" if int(hashlib.sha1(row_id.encode()).hexdigest(), 16) % 10 == 0 else "train"


def safe_id(s: str) -> str:
    """Filesystem-safe id ([A-Za-z0-9_.-])."""
    return re.sub(r"[^A-Za-z0-9_.-]", "_", s)


def load_alignment(proj: str, mix_id: str) -> tuple[Optional[int], Optional[float], str]:
    """Count alignment rows and mean match_rate from a local Raveform alignment file."""
    rel = f"{RF_REL}/alignments/{mix_id}.align.jsonl"
    p = os.path.join(proj, rel)
    if not os.path.exists(p):
        return None, None, ""
    n, rates = 0, []
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            n += 1
            try:
                rates.append(float(row.get("match_rate")))
            except (TypeError, ValueError):
                pass
    mr = round(sum(rates) / len(rates), 4) if rates else None
    return n, mr, f"{rel}#mix_id={mix_id}"


def load_raveform(proj: str) -> list[Mix]:
    """Parse Raveform mixes.jsonl (+ local alignment files when present)."""
    out: list[Mix] = []
    with open(os.path.join(proj, RF_REL, "mixes.jsonl"), encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            mid = str(d["id"])
            m = Mix(
                mix_id=mid, source="raveform", title=str(d.get("title") or ""),
                audio_url=str(d.get("audio_url") or ""), audio_source=str(d.get("audio_source") or ""),
                duration_s=float(d["duration"]) if d.get("duration") else None,
                n_total=int(d.get("num_total_tracks") or 0),
                n_identified=int(d.get("num_identified_tracks") or 0),
                n_timestamps=int(d.get("num_timestamps") or 0),
                n_transitions=int(d.get("num_available_transitions") or 0),
                tracklist_ref=f"{RF_REL}/mixes.jsonl#id={mid}",
                duration_lb_s=cue_lower_bound_s(d.get("tracklist") or []),
            )
            m.n_aligned, m.mean_match_rate, m.alignment_ref = load_alignment(proj, mid)
            out.append(m)
    return out


def load_djmix(proj: str) -> list[Mix]:
    """Parse the DJ Mix Dataset JSON (no durations, no alignments)."""
    with open(os.path.join(proj, DJ_REL), encoding="utf-8") as f:
        data = json.load(f)
    out: list[Mix] = []
    for d in data:
        mid = str(d["id"])
        tl = d.get("tracklist") or []
        out.append(Mix(
            mix_id=mid, source="djmix", title=str(d.get("title") or ""),
            audio_url=str(d.get("audio_url") or ""), audio_source=str(d.get("audio_source") or ""),
            duration_s=None,
            n_total=int(d.get("num_total_tracks") or 0),
            n_identified=int(d.get("num_identified_tracks") or 0),
            n_timestamps=int(d.get("num_timestamps") or 0),
            n_transitions=int(d.get("num_available_transitions") or 0),
            tracklist_ref=f"{DJ_REL}#id={mid}",
            duration_lb_s=cue_lower_bound_s(tl),
        ))
    return out


def eligible(m: Mix) -> bool:
    """Platform and duration filters (see module docstring)."""
    if platform_of(m.audio_url, m.audio_source) == "other" or not m.audio_url.startswith("http"):
        return False
    if m.n_total <= 0:
        return False
    if m.duration_s is not None:
        return MIN_DUR_S <= m.duration_s <= MAX_DUR_S
    return m.duration_lb_s is not None and MIN_DUR_S <= m.duration_lb_s <= MAX_DUR_S


def to_row(m: Mix) -> dict[str, str]:
    """Contract row for one mix."""
    rid = safe_id(("rf_" if m.source == "raveform" else "dj_") + m.mix_id)
    lic = LIC_RF if m.source == "raveform" else LIC_DJ
    dur = m.duration_s
    est = int(dur * BYTES_PER_S) if dur is not None else (
        int((m.duration_lb_s + 300.0) * BYTES_PER_S) if m.duration_lb_s is not None else None)
    return {
        "id": rid, "url": m.audio_url,
        "licence": f"audio: copyrighted, research-only (user-approved link fetch); annotations: {lic}",
        "licence_url": "https://creativecommons.org/licenses/by/4.0/" if m.source == "raveform" else "",
        "tier": "T1", "split": split_of(rid), "fetch_method": "ytdlp_audio", "fetch_url": m.audio_url,
        "out_ext": "", "expect_streams": "a",
        "duration_s": f"{dur:.3f}" if dur is not None else "",
        "est_bytes": str(est) if est is not None else "", "tar_offset": "", "tar_size": "",
        "platform": platform_of(m.audio_url, m.audio_source), "source_dataset": m.source,
        "mix_title": m.title, "n_tracks": str(m.n_total),
        "n_aligned": str(m.n_aligned) if m.n_aligned is not None else "",
        "completeness": f"{completeness(m):.4f}", "tracklist_ref": m.tracklist_ref,
        "alignment_ref": m.alignment_ref, "n_timestamps": str(m.n_timestamps),
        "n_identified": str(m.n_identified), "n_transitions": str(m.n_transitions),
        "mean_match_rate": "" if m.mean_match_rate is None else str(m.mean_match_rate),
        "duration_lb_s": "" if m.duration_lb_s is None else f"{m.duration_lb_s:.0f}",
    }


def select(rf: list[Mix], dj: list[Mix], n: int, max_dj: int) -> list[Mix]:
    """Dedupe (Raveform wins), filter, rank by completeness (ties by id), take top n."""
    rf_ids = {m.mix_id for m in rf}
    rf_urls = {m.audio_url.rstrip("/").lower() for m in rf}
    dj_only = [m for m in dj if m.mix_id not in rf_ids and m.audio_url.rstrip("/").lower() not in rf_urls]
    key = lambda m: (-completeness(m), m.mix_id)  # noqa: E731
    rf_ok = sorted((m for m in rf if eligible(m)), key=key)
    dj_ok = sorted((m for m in dj_only if eligible(m)), key=key)
    pick_dj = dj_ok[: min(max_dj, n)]
    pick = rf_ok[: n - len(pick_dj)] + pick_dj
    seen: set[str] = set()
    out: list[Mix] = []
    for m in sorted(pick, key=key):
        u = m.audio_url.rstrip("/").lower()
        if u in seen:
            continue
        seen.add(u)
        out.append(m)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--proj", required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--max-djmix", type=int, default=150)
    ap.add_argument("--emit-candidates", nargs=2, metavar=("K", "OUT"),
                    help="write top-K eligible Raveform mix ids (pre-alignment score) and exit")
    a = ap.parse_args()
    rf, dj = load_raveform(a.proj), load_djmix(a.proj)
    if a.emit_candidates:
        k, outp = int(a.emit_candidates[0]), a.emit_candidates[1]
        ok = sorted((m for m in rf if eligible(m)), key=lambda m: (-completeness(m), m.mix_id))[:k]
        with open(outp, "w", encoding="utf-8") as f:
            f.write("\n".join(m.mix_id for m in ok) + "\n")
        print(f"eligible raveform={sum(eligible(m) for m in rf)} wrote {len(ok)} candidates")
        return
    picked = select(rf, dj, a.n, a.max_djmix)
    outp = os.path.join(a.proj, "data/manifests/r_mixes.csv")
    os.makedirs(os.path.dirname(outp), exist_ok=True)
    with open(outp + ".tmp", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, quoting=csv.QUOTE_MINIMAL)
        w.writeheader()
        for m in picked:
            w.writerow(to_row(m))
    os.replace(outp + ".tmp", outp)
    print(f"wrote {len(picked)} rows -> {outp}")


if __name__ == "__main__":
    main()
