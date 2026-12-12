#!/usr/bin/env python3
"""Build ``data/manifests/a1_music.csv`` (T02, audio set A1: electronic / club music).

Two sources (metadata + tiny probes only; no bulk audio download):

(a) MTG-Jamendo ``raw_30s`` (tier T1, non-commercial research only). Track metadata comes
    from GitHub ``MTG/mtg-jamendo-dataset``; audio lives inside ~5 GB tars on the official
    mirror ``https://cdn.freesound.org/mtg-jamendo/raw_30s/audio/raw_30s_audio-NN.tar``.
    The mirror supports HTTP Range, so the tar headers are walked with Range requests
    (``index_jamendo_tar.py``) and each selected track becomes a ``tar_member`` row.
(b) Internet Archive netlabels (tier T0: CC0 / CC BY / CC BY-SA; NC/ND rejected). Items
    come from ``advancedsearch.php``; per-item ``/metadata/<id>`` picks 1-2 MP3 files.

All API responses are cached under ``data/raw/a1/meta/`` (untrusted data), so reruns are
offline. Output is deterministic (sorted inputs, sha1-based splits).

Usage::

    python -I scripts/data/build_a1_manifest.py --proj /cluster/vol1/radutv/omni_records [--probe]
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import hashlib
import json
import os
import re
import sys
import time
import urllib.parse
from pathlib import Path
from typing import Any

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from index_jamendo_tar import index_tar  # noqa: E402

GH_RAW = "https://raw.githubusercontent.com/MTG/mtg-jamendo-dataset/master/"
TAR_URL = "https://cdn.freesound.org/mtg-jamendo/raw_30s/audio/raw_30s_audio-{nn}.tar"
UA = {"User-Agent": "omnimix-t02-metadata/0.1 (research dataset manifest)"}

CONTRACT_COLS = ["id", "url", "licence", "licence_url", "tier", "split", "fetch_method",
                 "fetch_url", "out_ext", "expect_streams", "duration_s", "est_bytes",
                 "tar_offset", "tar_size"]
EXTRA_COLS = ["artist", "title", "genres", "source", "licence_flag"]

# Club / dance tags present in raw_30s_cleantags.tsv (``electronic`` alone is too broad:
# it also covers ambient/experimental, so it only counts together with one of these).
CLUB_TAGS = {
    "techno", "house", "trance", "edm", "dubstep", "drumnbass", "deephouse", "minimal",
    "electrohouse", "techhouse", "minimaltechno", "progressivehouse", "acidhouse",
    "psytrance", "hardtrance", "trancetechno", "technohouse", "dancehouse", "club",
    "electrodance", "breakbeat", "jungle", "eurodance", "garage", "hardcore", "dance",
}
MIN_DUR_S, MAX_DUR_S = 120.0, 900.0

IA_SUBJECTS = ["techno", "house", "trance", "electronic", "edm", '"drum and bass"',
               "dubstep", "minimal", '"deep house"', '"tech house"', "electro"]
IA_CLUB_WORDS = ("techno", "house", "trance", "minimal", "edm", "dubstep", "drum and bass",
                 "dnb", "electro", "club", "dance", "tech-house", "progressive", "breaks")


DEMO_TAGS = {"techno", "house", "trance", "minimal techno", "tech house", "tech-house", "deep house",
             "dubstep", "drum and bass", "drum & bass", "drum'n'bass", "dnb", "edm", "club",
             "progressive house", "electro house", "acid house", "minimal", "dance", "trance music",
             "hard techno", "dub techno", "acid techno", "progressive trance", "psytrance"}
DEMO_BAD = {"ambient", "drone", "noise", "pop", "folk", "experimental", "hip hop", "neofolk",
            "acoustic", "lo-fi", "darkwave", "downtempo"}
IA_STRICT_RE = r"\b(techno|tech[- ]?house|deep[- ]?house|house|trance|minimal techno|dubstep|drum (and|&|n) bass|dnb|edm|club)\b"


# ----------------------------------------------------------------------------- helpers
def sha1_frac(key: str) -> float:
    """Deterministic value in [0, 1) from the sha1 of ``key``."""
    return int(hashlib.sha1(key.encode("utf-8")).hexdigest()[:8], 16) / 2**32


def split_for(group_key: str, val_frac: float = 0.10) -> str:
    """``val`` for ~``val_frac`` of groups (by sha1), else ``train``."""
    return "val" if sha1_frac(group_key) < val_frac else "train"


def cached_get(sess: requests.Session, url: str, cache: Path, params: dict[str, Any] | None = None,
               retries: int = 4) -> bytes:
    """GET ``url`` (with ``params``) unless ``cache`` exists; store body in ``cache``."""
    if cache.exists() and cache.stat().st_size > 0:
        return cache.read_bytes()
    last: Exception | None = None
    for attempt in range(retries):
        try:
            r = sess.get(url, params=params, timeout=60, headers=UA)
            r.raise_for_status()
            cache.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache.with_suffix(cache.suffix + ".part")
            tmp.write_bytes(r.content)
            os.replace(tmp, cache)
            return r.content
        except Exception as e:  # noqa: BLE001 - retried, then re-raised
            last = e
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"GET failed: {url}: {last}")


def norm_text(s: str) -> str:
    """Lower-case alphanumerics only (for artist/title dedupe)."""
    return re.sub(r"[^0-9a-z\u0400-\u04ff]+", "", s.lower())


def safe_id(s: str) -> str:
    """Filesystem-safe id fragment (``[A-Za-z0-9_.-]``)."""
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s).strip("_")


# ----------------------------------------------------------------------------- (a) Jamendo
def read_tsv_tags(path: Path) -> list[dict[str, Any]]:
    """Parse an MTG-Jamendo TSV whose trailing columns are tags (one tag per column)."""
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        rd = csv.reader(f, delimiter="\t")
        next(rd)
        for r in rd:
            if len(r) < 5:
                continue
            rows.append({"track_id": r[0], "artist_id": r[1], "album_id": r[2], "path": r[3],
                         "duration": float(r[4]), "tags": [t.strip() for t in r[5:] if t.strip()]})
    return rows


def read_meta(path: Path) -> dict[str, dict[str, str]]:
    """Parse ``raw.meta.tsv`` -> {TRACK_ID: {title, artist, url}}."""
    out: dict[str, dict[str, str]] = {}
    with path.open(encoding="utf-8") as f:
        rd = csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        next(rd)
        for r in rd:
            if len(r) >= 8:
                out[r[0]] = {"title": r[3], "artist": r[4], "url": r[7]}
    return out


def jamendo_rows(proj: Path, n_tars: int, min_tracks: int) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Select club tracks from MTG-Jamendo raw_30s and map them to tar members."""
    meta_dir = proj / "data/raw/a1/meta/mtg_jamendo"
    sess = requests.Session()
    for name in ("raw_30s_cleantags.tsv", "raw.meta.tsv"):
        cached_get(sess, GH_RAW + "data/" + name, meta_dir / name)
    tracks = read_tsv_tags(meta_dir / "raw_30s_cleantags.tsv")
    meta = read_meta(meta_dir / "raw.meta.tsv")

    sel = []
    for t in tracks:
        genres = sorted({g.split("---", 1)[1] for g in t["tags"] if g.startswith("genre---")})
        if not (set(genres) & CLUB_TAGS):
            continue
        if not (MIN_DUR_S <= t["duration"] <= MAX_DUR_S):
            continue
        t["genres"] = genres
        sel.append(t)
    per_folder: dict[str, int] = {}
    for t in sel:
        per_folder[t["path"].split("/")[0]] = per_folder.get(t["path"].split("/")[0], 0) + 1
    # folders with most club tracks (ties -> lower number); deterministic
    folders = sorted(per_folder, key=lambda k: (-per_folder[k], k))[:n_tars]
    folders.sort()
    want = [t for t in sel if t["path"].split("/")[0] in folders]

    def _idx(nn: str) -> tuple[str, dict[str, Any]]:
        cache = meta_dir / f"tar_index_{nn}.json"
        if cache.exists():
            return nn, json.loads(cache.read_text())
        idx = index_tar(TAR_URL.format(nn=nn))
        tmp = cache.with_suffix(".json.part")
        tmp.write_text(json.dumps(idx))
        os.replace(tmp, cache)
        return nn, idx

    indexes: dict[str, dict[str, Any]] = {}
    with cf.ThreadPoolExecutor(max_workers=len(folders)) as ex:
        for nn, idx in ex.map(_idx, folders):
            indexes[nn] = idx

    rows: list[dict[str, str]] = []
    missing = 0
    for t in sorted(want, key=lambda x: x["track_id"]):
        nn = t["path"].split("/")[0]
        mem = indexes[nn]["members"].get(t["path"])
        if mem is None:
            missing += 1
            continue
        num = int(t["track_id"].split("_")[1])
        m = meta.get(t["track_id"], {})
        rows.append({
            "id": f"mtgj_{num}",
            "url": f"https://www.jamendo.com/track/{num}",
            "licence": "MTG-Jamendo dataset terms (non-commercial research only); track licence: unknown",
            "licence_url": "https://github.com/MTG/mtg-jamendo-dataset#license",
            "tier": "T1",
            "split": split_for("mtgj:" + t["artist_id"]),
            "fetch_method": "tar_member",
            "fetch_url": TAR_URL.format(nn=nn),
            "out_ext": "mp3",
            "expect_streams": "a",
            "duration_s": f"{t['duration']:.1f}",
            "est_bytes": str(mem["size"]),
            "tar_offset": str(mem["offset"]),
            "tar_size": str(mem["size"]),
            "artist": m.get("artist", ""),
            "title": m.get("title", ""),
            "genres": "|".join(t["genres"]),
            "source": "mtg-jamendo",
            "licence_flag": "NC-research-only",
        })
    stats = {"club_tracks_total": len(sel), "folders": folders,
             "per_folder": {k: per_folder[k] for k in folders}, "missing_in_tar": missing,
             "tar_bytes": {nn: indexes[nn]["tar_bytes"] for nn in folders}}
    if len(rows) < min_tracks:
        print(f"WARNING: only {len(rows)} Jamendo rows (< {min_tracks})", file=sys.stderr)
    return rows, stats


# ----------------------------------------------------------------------------- (b) archive.org
def parse_cc(licenseurl: str) -> tuple[str, str] | None:
    """Map a CC licence URL to (``CC BY 3.0``-style text, flag); None if NC/ND/unknown."""
    u = licenseurl.strip().lower()
    if "creativecommons.org" not in u:
        return None
    if "publicdomain/zero" in u:
        m = re.search(r"zero/([\d.]+)", u)
        return f"CC0 {m.group(1) if m else '1.0'}", ""
    m = re.search(r"/licenses/([a-z-]+)/([\d.]+)(?:/([a-z]{2,}))?", u)
    if not m:
        return None
    kind, ver, jur = m.group(1), m.group(2), m.group(3)
    if kind not in ("by", "by-sa"):
        return None  # rejects by-nc, by-nd, by-nc-sa, by-nc-nd, sampling, ...
    txt = f"CC {kind.upper()} {ver}" + (f" ({jur})" if jur else "")
    return txt, ("BY-SA (share-alike)" if kind == "by-sa" else "")


def parse_length(v: Any) -> float | None:
    """archive.org ``length``: seconds (``'312.45'``) or ``'mm:ss'`` / ``'h:mm:ss'``."""
    if v is None:
        return None
    s = str(v).strip()
    try:
        if ":" in s:
            sec = 0.0
            for p in s.split(":"):
                sec = sec * 60 + float(p)
            return sec
        return float(s)
    except ValueError:
        return None


def ia_search(sess: requests.Session, meta_dir: Path, rows_per_page: int = 5000) -> list[dict[str, Any]]:
    """Netlabel items with electronic/club subjects (licence filtered client-side:
    wildcard queries on ``licenseurl`` return a backend error)."""
    q = ("collection:(netlabels) AND mediatype:(audio) AND subject:(" + " OR ".join(IA_SUBJECTS) + ")")
    docs: list[dict[str, Any]] = []
    for page in (1, 2):
        body = cached_get(sess, "https://archive.org/advancedsearch.php",
                          meta_dir / f"search_p{page}.json",
                          params={"q": q, "fl[]": ["identifier", "title", "creator", "licenseurl",
                                                   "subject", "downloads"],
                                  "sort[]": "downloads desc", "rows": rows_per_page,
                                  "page": page, "output": "json"})
        j = json.loads(body)
        if "response" not in j:
            raise RuntimeError(f"advancedsearch error: {body[:300]!r}")
        docs.extend(j["response"]["docs"])
        if page * rows_per_page >= j["response"]["numFound"]:
            break
    return docs


def ia_rows(proj: Path, n_items: int, per_item: int, n_demo: int) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """T0 rows from Internet Archive netlabel items."""
    meta_dir = proj / "data/raw/a1/meta/archive_org"
    sess = requests.Session()
    docs = ia_search(sess, meta_dir)
    cands = []
    rejected = 0
    for d in docs:
        lic = parse_cc(str(d.get("licenseurl", "")))
        if lic is None:
            rejected += 1
            continue
        creator = d.get("creator", "")
        creator = creator[0] if isinstance(creator, list) and creator else str(creator)
        subj = d.get("subject", "")
        subj = "; ".join(subj) if isinstance(subj, list) else str(subj)
        cands.append({"identifier": d["identifier"], "creator": creator.strip(), "subject": subj,
                      "title": str(d.get("title", "")), "licence": lic[0], "flag": lic[1],
                      "licence_url": str(d["licenseurl"]).strip()})
    # one item per creator, deterministic pseudo-random order; prefer club words in subject
    def club(c: dict[str, Any]) -> bool:
        s = (c["subject"] + " " + c["title"]).lower()
        return any(w in s for w in IA_CLUB_WORDS)
    def strict(c: dict[str, Any]) -> bool:
        s = (c["subject"] + " " + c["title"]).lower().replace("genetic trance", "")
        return re.search(IA_STRICT_RE, s) is not None
    cands.sort(key=lambda c: (not strict(c), not club(c), sha1_frac("ia:" + c["identifier"])))
    seen: set[str] = set()
    picked = []
    for c in cands:
        key = c["creator"].lower() or c["identifier"]
        if key in seen:
            continue
        seen.add(key)
        picked.append(c)
        if len(picked) >= n_items:
            break

    def _meta(c: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None]:
        ident = c["identifier"]
        try:
            body = cached_get(sess, f"https://archive.org/metadata/{urllib.parse.quote(ident)}",
                              meta_dir / "items" / f"{safe_id(ident)}.json")
            return c, json.loads(body)
        except Exception as e:  # noqa: BLE001
            print(f"metadata failed {ident}: {e}", file=sys.stderr)
            return c, None

    with cf.ThreadPoolExecutor(max_workers=6) as ex:
        metas = list(ex.map(_meta, picked))

    rows: list[dict[str, str]] = []
    for c, m in metas:
        if not m or "files" not in m:
            continue
        # item-level licence from metadata overrides search doc if present
        lic_url = str(m.get("metadata", {}).get("licenseurl", c["licence_url"])).strip()
        lic = parse_cc(lic_url)
        if lic is None:
            continue
        files = []
        for f in m["files"]:
            fmt = str(f.get("format", ""))
            if fmt not in ("VBR MP3", "320Kbps MP3", "256Kbps MP3", "192Kbps MP3", "128Kbps MP3"):
                continue
            dur = parse_length(f.get("length"))
            if dur is None or not (MIN_DUR_S <= dur <= MAX_DUR_S) or not f.get("size"):
                continue
            pref = {"320Kbps MP3": 0, "VBR MP3": 1, "256Kbps MP3": 2, "192Kbps MP3": 3}.get(fmt, 4)
            files.append((pref, f["name"], dur, int(f["size"]), f))
        # one file per original track: group by the `original` field (derivatives) or own
        # name (originals), then by normalized title; prefer source=original, then 320k > VBR.
        groups: dict[str, tuple[int, str, float, int, dict[str, Any]]] = {}
        for x in sorted(files, key=lambda x: (x[4].get("source") != "original", x[0], x[1])):
            f = x[4]
            orig = str(f.get("original") or x[1]) if f.get("source") == "derivative" else x[1]
            orig_key = re.sub(r"(_vbr|_64kb|_128kb|_320kb)?\.(mp3|flac|wav|ogg)$", "", orig.lower())
            tkey = norm_text(str(f.get("title") or "")) or norm_text(orig_key.rsplit("/", 1)[-1])
            if orig_key in groups or ("t:" + tkey) in groups:
                continue
            groups[orig_key] = x
            groups["t:" + tkey] = x
        uniq: dict[int, tuple[int, str, float, int, dict[str, Any]]] = {}
        for x in sorted({id(v): v for v in groups.values()}.values(), key=lambda x: x[1]):
            uniq.setdefault(round(x[2]), x)  # same rounded length -> same song
        files = sorted(uniq.values(), key=lambda x: x[1])[:per_item]
        if not files:
            continue
        ident = c["identifier"]
        meta_md = m.get("metadata", {})
        for n, (_, name, dur, size, f) in enumerate(files):
            artist = str(f.get("artist") or f.get("creator") or c["creator"])
            rows.append({
                "id": f"ia_{safe_id(ident)}_{n}",
                "url": f"https://archive.org/details/{ident}",
                "licence": lic[0],
                "licence_url": lic_url,
                "tier": "T0",
                "split": split_for("ia:" + (c["creator"].lower() or ident)),
                "fetch_method": "http",
                "fetch_url": f"https://archive.org/download/{urllib.parse.quote(ident)}/"
                             f"{urllib.parse.quote(name, safe='/')}",
                "out_ext": "mp3",
                "expect_streams": "a",
                "duration_s": f"{dur:.1f}",
                "est_bytes": str(size),
                "tar_offset": "",
                "tar_size": "",
                "artist": artist,
                "title": str(f.get("title") or name.rsplit("/", 1)[-1]),
                "genres": c["subject"][:200],
                "source": "archive.org-netlabels",
                "licence_flag": lic[1],
                "_club": "1" if club(c) else "",
                "_creator": c["creator"].lower() or ident,
                "_strict": "1" if strict(c) else "",
                "_md_title": str(meta_md.get("title", "")),
            })
    # cross-item dedupe by normalized artist+title (rows are in deterministic order)
    seen_at: set[str] = set()
    kept = []
    for r in rows:
        k = norm_text(r["artist"]) + "|" + norm_text(r["title"])
        if k in seen_at:
            continue
        seen_at.add(k)
        kept.append(r)
    dup_cross = len(rows) - len(kept)
    rows = kept
    # demo_test: n_demo tracks from distinct creators whose item subject/title has a strict
    # 4/4 club word, non-SA preferred (deterministic). Sibling tracks of those creators are
    # dropped so the demo artists never appear in train/val.
    def demo_ok(r: dict[str, str]) -> bool:
        tags = {t.strip().lower() for t in r["genres"].split(";")}
        return bool(tags & DEMO_TAGS) and not (tags & DEMO_BAD)
    pool = sorted([r for r in rows if demo_ok(r) and r["id"].endswith("_0")
                   and not re.search(r"remix|cover|rmx|edit", r["title"].lower())],
                  key=lambda r: (r["licence_flag"] != "", sha1_frac("demo:" + r["id"])))
    used: set[str] = set()
    for r in pool:
        if sum(1 for x in rows if x["split"] == "demo_test") >= n_demo:
            break
        a = norm_text(r["artist"])
        if r["_creator"] in used or a in used:
            continue
        used.update({r["_creator"], a})
        r["split"] = "demo_test"
    n_before = len(rows)
    # demo artists/creators never appear in train/val
    rows = [r for r in rows if r["split"] == "demo_test"
            or (r["_creator"] not in used and norm_text(r["artist"]) not in used)]
    dropped_siblings = n_before - len(rows)
    for r in rows:
        for k in ("_club", "_creator", "_md_title", "_strict"):
            r.pop(k)
    stats = {"search_docs": len(docs), "licence_ok": len(cands), "licence_rejected": rejected,
             "items_picked": len(picked), "items_with_tracks": len({r["url"] for r in rows}),
             "dropped_demo_sibling_tracks": dropped_siblings,
             "dropped_cross_item_duplicates": dup_cross}
    return rows, stats


# ----------------------------------------------------------------------------- probes
def probe(rows: list[dict[str, str]], out: Path) -> dict[str, Any]:
    """HEAD two archive.org fetch_urls and read the first 4 KB of one tar member."""
    res: dict[str, Any] = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    sess = requests.Session()
    ia = [r for r in rows if r["fetch_method"] == "http"][:2]
    res["ia_head"] = []
    for r in ia:
        h = sess.head(r["fetch_url"], allow_redirects=True, timeout=60, headers=UA)
        res["ia_head"].append({"id": r["id"], "status": h.status_code, "final_url": h.url,
                               "content_length": h.headers.get("Content-Length"),
                               "est_bytes": r["est_bytes"],
                               "content_type": h.headers.get("Content-Type")})
    jm = [r for r in rows if r["fetch_method"] == "tar_member"][:1]
    for r in jm:
        off = int(r["tar_offset"])
        g = sess.get(r["fetch_url"], headers={**UA, "Range": f"bytes={off}-{off + 4095}"}, timeout=60)
        b = g.content
        ok = b[:3] == b"ID3" or (len(b) > 1 and b[0] == 0xFF and (b[1] & 0xE0) == 0xE0)
        res["tar_member_probe"] = {"id": r["id"], "status": g.status_code, "bytes": len(b),
                                   "first4": b[:4].hex(), "mp3_or_id3": ok}
    out.write_text(json.dumps(res, indent=2))
    return res


def main() -> None:
    """Build the manifest; print a JSON summary."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--proj", type=Path, default=Path("/cluster/vol1/radutv/omni_records"))
    ap.add_argument("--n-tars", type=int, default=6, help="MTG-Jamendo tars to index")
    ap.add_argument("--ia-items", type=int, default=70, help="archive.org items to inspect")
    ap.add_argument("--ia-per-item", type=int, default=2)
    ap.add_argument("--n-demo", type=int, default=8)
    ap.add_argument("--probe", action="store_true")
    a = ap.parse_args()

    jrows, jstats = jamendo_rows(a.proj, a.n_tars, 300)
    irows, istats = ia_rows(a.proj, a.ia_items, a.ia_per_item, a.n_demo)
    # cross-source hygiene: demo_test artists must not appear anywhere else (incl. Jamendo),
    # and an artist+title already present as T0 is not repeated as T1.
    demo_artists = {norm_text(r["artist"]) for r in irows if r["split"] == "demo_test"}
    t0_keys = {norm_text(r["artist"]) + "|" + norm_text(r["title"]) for r in irows}
    n_j = len(jrows)
    jrows = [r for r in jrows if norm_text(r["artist"]) not in demo_artists
             and norm_text(r["artist"]) + "|" + norm_text(r["title"]) not in t0_keys]
    jstats["dropped_cross_source"] = n_j - len(jrows)
    seen_j: set[str] = set()
    jd = []
    for r in jrows:
        k = norm_text(r["artist"]) + "|" + norm_text(r["title"])
        if k in seen_j:
            continue
        seen_j.add(k)
        jd.append(r)
    jstats["dropped_dup_artist_title"] = len(jrows) - len(jd)
    jrows = jd
    rows = jrows + irows
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids)), "duplicate ids"
    out = a.proj / "data/manifests/a1_music.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".csv.part")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CONTRACT_COLS + EXTRA_COLS, quoting=csv.QUOTE_MINIMAL)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, out)

    summ: dict[str, Any] = {"manifest": str(out), "rows": len(rows), "jamendo": jstats, "ia": istats}
    cnt: dict[str, int] = {}
    lic: dict[str, int] = {}
    for r in rows:
        k = f"{r['source']}/{r['tier']}/{r['split']}"
        cnt[k] = cnt.get(k, 0) + 1
        if r["tier"] == "T0":
            lk = r["licence"].split(" (")[0]
            lic[lk] = lic.get(lk, 0) + 1
    summ["counts"] = dict(sorted(cnt.items()))
    summ["t0_licences"] = dict(sorted(lic.items()))
    summ["est_gb"] = {s: round(sum(int(r["est_bytes"]) for r in rows if r["source"] == s) / 1e9, 3)
                      for s in sorted({r["source"] for r in rows})}
    if a.probe:
        summ["probe"] = probe(rows, a.proj / "data/raw/a1/meta/probe_results.json")
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
