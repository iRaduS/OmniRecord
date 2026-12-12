#!/usr/bin/env python3
"""Write ``data/manifests/demo_pexels.csv``: hand-picked Pexels clips for the OmniMix demo (T02).

The picks below were chosen by hand (title + duration from
``docs/pexels_festival_candidates.csv``, then a visual check of each clip's thumbnail) so that
they can pass as ONE night-time festival: crowd, stage lights/lasers, DJ, pyro, drone shots.
This is ordinary licensed use of individually chosen clips (docs/DATA_SOURCES.md section 0),
not bulk collection. The script itself makes NO network requests; it only joins the literal
pick list with the local candidates CSV and writes the manifest following
``scripts/data/MANIFEST_CONTRACT.md``.

Download URL (checked 12 Dec 2026 ~03:44 EET, 3 header-only requests, browser User-Agent):
  * ``HEAD https://www.pexels.com/download/video/2022395/`` -> 302 (Cloudflare, no block),
    ``Location: https://videos.pexels.com/video-files/2022395/2022395-hd_1920_1080_30fps.mp4``
  * ``HEAD`` of that videos.pexels.com URL -> 200, video/mp4, Content-Length 8,211,691 bytes
    (13 s clip, ~0.63 MB/s), Accept-Ranges: bytes (resumable).
  * ``HEAD https://www.pexels.com/download/video/7722232/?fps=25&h=1080&w=1920`` -> 404, so
    query-string quality hints do NOT work on this endpoint (at least in that form).
  The default redirect therefore is used as ``fetch_url``. It gave 1080p for the one clip
  tested; for other (newer) clips the default rendition may be larger (e.g. 4K) -- the fetcher
  should log the final redirect URL and ffprobe the result. Rendition file names on
  videos.pexels.com (``<id>-hd_1920_1080_<fps>fps.mp4``) cannot be derived without knowing the
  fps, so they are not guessed here.

Usage::

    python3 -I scripts/data/build_demo_pexels_manifest.py [--proj /cluster/vol1/radutv/omni_records]
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

#: Contract columns (MANIFEST_CONTRACT.md), in order, then set-specific columns.
CONTRACT_COLS: list[str] = [
    "id", "url", "licence", "licence_url", "tier", "split", "fetch_method", "fetch_url",
    "out_ext", "expect_streams", "duration_s", "est_bytes", "tar_offset", "tar_size",
]
EXTRA_COLS: list[str] = [
    "title", "view_count", "scene", "pick_reason", "thumbnail_url", "thumb_checked",
]

#: Measured exact sizes (bytes) from HEAD requests; others are estimated.
EXACT_BYTES: dict[int, int] = {2022395: 8_211_691}
#: Estimate for 1080p stock clips, bytes per second of duration (brief: ~1.0e6 B/s).
EST_BYTES_PER_S: float = 1.0e6

# (pexels_id, scene, thumbnail_url, thumb_checked, one-line reason)
# thumbnail_url: Pexels-400k `thumbnail` value (via the HF dataset viewer) or, for old ids, the
# free-video-<id>.jpg URL that returned 200;
# thumb_checked = "yes" only if the thumbnail was actually viewed by the curator.
PICKS: list[tuple[int, str, str, str, str]] = [
    # --- thumbnail viewed by the curator (thumb_checked="yes"): written to demo_pexels.csv ---
    (2022395, 'crowd', 'https://images.pexels.com/videos/2022395/free-video-2022395.jpg', "yes", 'hands up silhouettes under blue stage beams and haze, indoor night show'),
    (2022396, 'crowd', 'https://images.pexels.com/videos/2022396/free-video-2022396.jpg', "yes", 'hands-up crowd in red light with stage lights and screen behind'),
    (1692701, 'drone', 'https://images.pexels.com/videos/1692701/free-video-1692701.jpg', "yes", 'aerial night shot of lit festival stage and packed crowd'),
    (2361938, 'drone', 'https://images.pexels.com/videos/2361938/free-video-2361938.jpg', "yes", 'aerial night shot of big lit stage with pink/blue lights over crowd'),
    (3042698, 'drone', 'https://images.pexels.com/videos/3042698/free-video-3042698.jpg', "yes", 'top-down night aerial of open-air stage and dense crowd with phone lights'),
    (857173, 'stage', 'https://images.pexels.com/videos/857173/free-video-857173.jpg', "yes", 'band on stage with coloured spotlights, crowd silhouettes in front'),
    (854394, 'pyro', 'https://images.pexels.com/videos/854394/free-video-854394.jpg', "yes", 'colour fireworks burst against black sky, no city visible (finale insert)'),
    (855639, 'pyro', 'https://images.pexels.com/videos/855639/free-video-855639.jpg', "yes", 'orange smoke and pyro glow at night (stage pyro / CO2 feel)'),
    (3134818, 'lights', 'https://images.pexels.com/videos/3134818/free-video-3134818.jpg', "yes", 'green laser beams through haze from a moving-head fixture'),
    (2487916, 'lights', 'https://images.pexels.com/videos/2487916/free-video-2487916.jpg', "yes", 'mirror ball and coloured club lights in the dark'),
    (1534965, 'lights', 'https://images.pexels.com/videos/1534965/free-video-1534965.jpg', "yes", 'stage fresnel spotlight glowing in the dark (light-rig insert)'),
    (3134610, 'lights', 'https://images.pexels.com/videos/3134610/free-video-3134610.jpg', "yes", 'blue LED stage lights, defocused, dark background'),
    (3196427, 'dj', 'https://images.pexels.com/videos/3196427/free-video-3196427.jpg', "yes", 'DJ mixer and headphones in dark booth with red/blue light'),
    (3134595, 'dj', 'https://images.pexels.com/videos/3134595/free-video-3134595.jpg', "yes", 'DJ hands scratching on deck, dark club light'),
    (855864, 'dj', 'https://images.pexels.com/videos/855864/free-video-855864.jpg', "yes", 'DJ controller and headphones lit by blue LEDs'),
    # --- thumbnail URL from the HF dataset viewer (datasets-server.huggingface.co/filter on
    # jovianzm/Pexels-400k, column `thumbnail`), thumbnail viewed by the curator ---
    (3941289, 'crowd', 'https://images.pexels.com/videos/3941289/pexels-photo-3941289.jpeg', "yes", 'top-down night aerial of a dense crowd with phone lights'),
    (3941288, 'drone', 'https://images.pexels.com/videos/3941288/pexels-photo-3941288.jpeg', "yes", 'top-down night aerial of crowd under purple light'),
    (3941287, 'drone', 'https://images.pexels.com/videos/3941287/pexels-photo-3941287.jpeg', "yes", 'night aerial of big festival main stage with blue beams'),
    (3941290, 'drone', 'https://images.pexels.com/videos/3941290/pexels-photo-3941290.jpeg', "yes", 'night aerial of lit festival stage and crowd'),
    (4916733, 'drone', 'https://images.pexels.com/videos/4916733/pexels-photo-4916733.jpeg', "yes", 'night aerial of open-air stage with lights and crowd (buildings around square)'),
    (10050959, 'drone', 'https://images.pexels.com/videos/10050959/concert-drone-camera-festival-of-lights-10050959.jpeg', "yes", 'dim night aerial of an amphitheatre stage with lights'),
    (9003204, 'dj', 'https://images.pexels.com/videos/9003204/concert-dj-music-nightclub-9003204.jpeg', "yes", 'DJ behind decks, hands-up crowd, green smoke'),
    (13306927, 'lights', 'https://images.pexels.com/videos/13306927/pexels-photo-13306927.jpeg', "yes", 'single pink laser beam on black (laser insert)'),
    (10883761, 'lights', 'https://images.pexels.com/videos/10883761/lights-live-music-showtime-stage-10883761.jpeg', "yes", 'blue stage light rays in the dark'),
    (12991802, 'lights', 'https://images.pexels.com/videos/12991802/artificial-light-backlight-black-light-blue-light-12991802.jpeg', "yes", 'blue/purple stage spots with haze, low angle'),
    (9456200, 'stage', 'https://images.pexels.com/videos/9456200/color-concert-festival-music-9456200.jpeg', "yes", 'night time-lapse of open-air festival field with lit stage'),
    (9737884, 'stage', 'https://images.pexels.com/videos/9737884/concert-drummer-lights-night-9737884.jpeg', "yes", 'drummer in teal haze and stage light'),
    # Rejected after viewing: 9999125, 7722232, 12525478 (portrait/vertical video), 3134607 (laser
    # product shot), 854395 (b/w), 2941128/2941129/2941105/2912921/856066/856121/853753 (daytime),
    # 2618110 (fireworks over town), 2432400 (balloons in lit arena), 1535482 (duplicate of 1534965).
    # --- title-only picks: dataset-viewer lookup timed out, thumbnail NOT viewed;
    # thumb_checked="no" -> written to demo_pexels_pending.csv, NOT to demo_pexels.csv ---
    (9455256, 'crowd', "", "no", 'title: crowd of people at a rave party'),
    (14670415, 'crowd', "", "no", 'title: people dancing and cheering at a rave party'),
    (3792293, 'crowd', "", "no", 'title: arms raised, audience, concert'),
    (7722983, 'dj', "", "no", 'title: dj performing on stage'),
    (9004394, 'dj', "", "no", 'title: a disc jockey performing on a stage'),
]


def build_rows(proj: Path) -> list[dict[str, str]]:
    """Join PICKS with the candidates CSV and return manifest rows (one dict per clip)."""
    cand_path = proj / "docs" / "pexels_festival_candidates.csv"
    with cand_path.open(newline="", encoding="utf-8") as fh:
        cand = {int(r["pexels_id"]): r for r in csv.DictReader(fh)}
    ids = [p[0] for p in PICKS]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate pexels id in PICKS")
    rows: list[dict[str, str]] = []
    for pid, scene, thumb, checked, reason in PICKS:
        if pid not in cand:
            raise KeyError(f"pexels id {pid} not in {cand_path}")
        if scene not in {"crowd", "stage", "dj", "lights", "pyro", "drone", "other"}:
            raise ValueError(f"bad scene {scene!r} for {pid}")
        c = cand[pid]
        dur = int(c["duration_s"])
        est = EXACT_BYTES.get(pid, int(round(dur * EST_BYTES_PER_S)))
        rows.append({
            "id": f"pexels_{pid}",
            "url": f"https://www.pexels.com/video/{pid}/",
            "licence": "Pexels License",
            "licence_url": "https://www.pexels.com/license/",
            "tier": "T0",
            "split": "demo_test",
            "fetch_method": "http",
            "fetch_url": f"https://www.pexels.com/download/video/{pid}/",
            "out_ext": "mp4",
            "expect_streams": "v",
            "duration_s": str(dur),
            "est_bytes": str(est),
            "tar_offset": "",
            "tar_size": "",
            "title": c["title"],
            "view_count": str(int(float(c["view_count"]))),
            "scene": scene,
            "pick_reason": reason,
            "thumbnail_url": thumb,
            "thumb_checked": checked,
        })
    return rows


def main() -> None:
    """CLI entry point: write data/manifests/demo_pexels.csv and print a per-scene summary."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--proj", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    out = a.out or a.proj / "data" / "manifests" / "demo_pexels.csv"
    pending_out = out.with_name(out.stem + "_pending.csv")
    rows = build_rows(a.proj)
    checked = [r for r in rows if r["thumb_checked"] == "yes"]
    pending = [r for r in rows if r["thumb_checked"] != "yes"]
    out.parent.mkdir(parents=True, exist_ok=True)
    for path, sel in ((out, checked), (pending_out, pending)):
        tmp = path.with_suffix(".csv.tmp")
        with tmp.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=CONTRACT_COLS + EXTRA_COLS, quoting=csv.QUOTE_MINIMAL)
            w.writeheader()
            w.writerows(sel)
        tmp.replace(path)
        per_scene: dict[str, int] = {}
        for r in sel:
            per_scene[r["scene"]] = per_scene.get(r["scene"], 0) + 1
        tot_s = sum(int(r["duration_s"]) for r in sel)
        tot_b = sum(int(r["est_bytes"]) for r in sel)
        print(f"wrote {path}: {len(sel)} clips, {tot_s} s, est {tot_b / 1e6:.1f} MB; "
              f"per scene {per_scene}")


if __name__ == "__main__":
    main()
