"""Build VideoX-Fun metadata, the merged windows table and held-out bridge pairs for L1 (task T03).

Inputs (all under ``data/v1/`` unless noted):
- ``windows_base.csv`` (``scripts/v1/shots_windows.py``), ``tags.csv`` (``scripts/v1/tag_siglip.py``),
  ``siglip/windows_index.csv``, ``text_emb/cache.pt`` (``scripts/v1/text_emb.py``);
- demo-test Pexels clips ``data/raw/demo/*.mp4`` + ``data/manifests/demo_pexels.csv`` (never used for training).

Outputs (atomic writes):
- ``windows.csv``: windows_base + tags + ``siglip_row`` + ``text_cached``;
- ``metadata_train.json`` / ``metadata_val.json``: VideoX-Fun list of
  ``{file_path (absolute), text, type: "video", width, height}``, only windows whose clip exists and
  whose caption is in the umT5 cache;
- ``val_pairs.json``: 8 intra-shot pairs with ground-truth middles, 8 cross-shot pairs (last frame of
  a val shot -> first frame of the next val shot of the same video), up to 8 demo pairs (Pexels);
  frames as 832x480 PNGs in ``val_pairs/``;
- ``extra_captions.txt``: captions used by the pairs (fed to ``text_emb.py --extra-captions``).

Usage: ``python scripts/v1/build_metadata.py`` (idempotent; prints counts by type and split).
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import torch

PROJ = Path("/cluster/vol1/radutv/omni_records")
sys.path.insert(0, str(PROJ / "src"))
from omnimix.captions import bridge_prompt  # noqa: E402

V1 = PROJ / "data/v1"
W, H = 832, 480
N_INTRA, N_CROSS, N_DEMO = 8, 8, 8
DEMO_SCENE = {"drone": ("drone_aerial", "drone"), "lights": ("lasers_lights", "handheld"), "dj": ("dj_booth", "handheld"),
              "crowd": ("crowd", "handheld"), "stage": ("stage", "handheld"), "pyro": ("pyro", "handheld")}


def _h(s: str) -> str:
    return hashlib.sha1(s.encode()).hexdigest()


def _read_csv(p: Path) -> List[Dict[str, str]]:
    if not p.exists():
        return []
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


def _atomic_json(obj, p: Path) -> None:
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1, ensure_ascii=False)
    os.replace(tmp, p)


def _clip_frame(clip: Path, idx: int) -> np.ndarray:
    """Return frame ``idx`` (0-based; -1 = last) of a clip as RGB uint8 [H, W, 3]."""
    cap = cv2.VideoCapture(str(clip))
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()
    if not frames:
        raise RuntimeError(f"cannot read {clip}")
    return cv2.cvtColor(frames[idx], cv2.COLOR_BGR2RGB)


def _save_png(rgb: np.ndarray, p: Path) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(p), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def _demo_frame(src: Path, t: float, out: Path) -> bool:
    """Grab the frame at ``t`` s, scale + centre-crop to 832x480, write PNG; False on failure."""
    vf = f"scale={W}:{H}:force_original_aspect_ratio=increase:flags=bicubic,crop={W}:{H},setsar=1"
    r = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-ss", f"{t:.3f}", "-i", str(src),
                        "-frames:v", "1", "-vf", vf, str(out)], capture_output=True, timeout=120)
    return r.returncode == 0 and out.exists()


def _probe(src: Path) -> Dict[str, float]:
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=width,height:format=duration", "-of", "json", str(src)],
                       capture_output=True, text=True, timeout=60)
    j = json.loads(r.stdout)
    s = j["streams"][0]
    return {"w": float(s["width"]), "h": float(s["height"]), "dur": float(j["format"]["duration"])}


def build_pairs(rows: List[Dict[str, str]]) -> List[Dict]:
    """Select held-out pairs deterministically (sha1 order, distinct videos where possible)."""
    pdir = V1 / "val_pairs"
    pdir.mkdir(parents=True, exist_ok=True)
    val = [r for r in rows if r["split"] == "val" and r["type"] == "intra" and r.get("caption")
           and r["text_cached"] == "1" and r["qa_flagged"] == "0"]
    pairs: List[Dict] = []
    # intra-shot: first + last frame of a val window, GT middle = the clip itself
    used = set()
    for r in sorted(val, key=lambda r: _h("intra" + r["window_id"])):
        if len([p for p in pairs if p["kind"] == "intra"]) >= N_INTRA:
            break
        if r["video_id"] in used:
            continue
        used.add(r["video_id"])
        clip = PROJ / r["clip_path"]
        pid = f"intra_{len(used) - 1:02d}"
        a, b = pdir / f"{pid}_a.png", pdir / f"{pid}_b.png"
        _save_png(_clip_frame(clip, 0), a)
        _save_png(_clip_frame(clip, -1), b)
        pairs.append({"pair_id": pid, "kind": "intra", "start_image": str(a), "end_image": str(b),
                      "caption": r["caption"], "gt_clip": str(clip), "window_id": r["window_id"],
                      "video_id": r["video_id"], "tier": "T1"})
    # cross-shot: last frame of shot A -> first frame of the next val shot B (same video)
    by_vid: Dict[str, Dict[str, List[Dict[str, str]]]] = defaultdict(lambda: defaultdict(list))
    for r in val:
        by_vid[r["video_id"]][r["shot_a"]].append(r)
    cands = []
    for vid, shots in by_vid.items():
        order = sorted(shots, key=lambda s: float(min(float(x["t_start_s"]) for x in shots[s])))
        for sa, sb in zip(order, order[1:]):
            wa = max(shots[sa], key=lambda x: float(x["t_start_s"]))
            wb = min(shots[sb], key=lambda x: float(x["t_start_s"]))
            cands.append((vid, wa, wb))
    used = set()
    n = 0
    for vid, wa, wb in sorted(cands, key=lambda c: _h("cross" + c[1]["window_id"] + c[2]["window_id"])):
        if n >= N_CROSS:
            break
        if vid in used and len(used) < len(by_vid):
            continue
        used.add(vid)
        pid = f"cross_{n:02d}"
        a, b = pdir / f"{pid}_a.png", pdir / f"{pid}_b.png"
        _save_png(_clip_frame(PROJ / wa["clip_path"], -1), a)
        _save_png(_clip_frame(PROJ / wb["clip_path"], 0), b)
        pairs.append({"pair_id": pid, "kind": "cross", "start_image": str(a), "end_image": str(b),
                      "caption": wa["caption"], "gt_clip": None, "window_a": wa["window_id"], "window_b": wb["window_id"],
                      "video_id": vid, "tier": "T1"})
        n += 1
    # demo pairs from the demo-test Pexels clips (T0; never used for training)
    demo = {r["id"]: r for r in _read_csv(PROJ / "data/manifests/demo_pexels.csv")}
    clips = []
    for p in sorted((PROJ / "data/raw/demo").glob("*.mp4")):
        try:
            pr = _probe(p)
        except Exception:  # noqa: BLE001
            continue
        if pr["w"] / pr["h"] >= 1.3 and pr["dur"] > 2.0:
            clips.append((p, pr))
    clips.sort(key=lambda c: _h("demo" + c[0].stem))
    for i in range(min(N_DEMO, len(clips) // 2)):
        (pa, pra), (pb, _) = clips[2 * i], clips[2 * i + 1]
        pid = f"demo_{i:02d}"
        a, b = pdir / f"{pid}_a.png", pdir / f"{pid}_b.png"
        ok = _demo_frame(pa, max(pra["dur"] - 0.5, 0.0), a) and _demo_frame(pb, 0.5, b)
        if not ok:
            continue
        sc = demo.get(pa.stem, {}).get("scene", "crowd").strip().lower()
        scene, cam = DEMO_SCENE.get(sc, ("crowd", "handheld"))
        pairs.append({"pair_id": pid, "kind": "demo", "start_image": str(a), "end_image": str(b),
                      "caption": bridge_prompt(scene, "night", cam), "gt_clip": None,
                      "clip_a": str(pa), "clip_b": str(pb), "tier": "T0"})
    return pairs


def main() -> None:
    """Merge tables, write metadata + pairs, print counts."""
    base = _read_csv(V1 / "windows_base.csv")
    tags = {r["window_id"]: r for r in _read_csv(V1 / "tags.csv")}
    sig = {r["window_id"]: r["row"] for r in _read_csv(V1 / "siglip/windows_index.csv")}
    # intra clips with a cut-like jump (scripts/v1/qa_clip_cuts.py) may hide a missed hard cut: keep them
    # in windows.csv but out of the metadata and the pairs
    qa = {r["window_id"] for r in _read_csv(V1 / "windows_qa_flags.csv") if r.get("flagged") == "True"}
    cache_p = V1 / "text_emb/cache.pt"
    cached = set(torch.load(cache_p, map_location="cpu", weights_only=False)["entries"]) if cache_p.exists() else set()
    rows = []
    for r in base:
        t = tags.get(r["window_id"], {})
        r = dict(r)
        for k in ("scene", "scene_score", "tod", "tod_score", "camera", "camera_score", "caption"):
            r[k] = t.get(k, "")
        r["siglip_row"] = sig.get(r["window_id"], "")
        r["text_cached"] = "1" if r["caption"] and r["caption"] in cached else "0"
        r["clip_exists"] = "1" if (PROJ / r["clip_path"]).exists() else "0"
        r["qa_flagged"] = "1" if r["window_id"] in qa else "0"
        rows.append(r)
    if rows:
        tmp = V1 / "windows.csv.tmp"
        with open(tmp, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        os.replace(tmp, V1 / "windows.csv")
    counts: Counter = Counter()
    for split in ("train", "val"):
        meta = []
        for r in rows:
            if r["split"] != split or r["text_cached"] != "1" or r["clip_exists"] != "1" or r["qa_flagged"] == "1":
                continue
            meta.append({"file_path": str(PROJ / r["clip_path"]), "text": r["caption"], "type": "video",
                         "width": W, "height": H})
            counts[(split, r["type"])] += 1
        _atomic_json(meta, V1 / f"metadata_{split}.json")
    # freeze the pairs once complete, so later reruns (new videos) do not change the held-out set
    old = json.load(open(V1 / "val_pairs.json")) if (V1 / "val_pairs.json").exists() else []
    kinds = Counter(p["kind"] for p in old)
    if (kinds["intra"] >= N_INTRA and kinds["cross"] >= N_CROSS and kinds["demo"] >= N_DEMO
            and all(os.path.exists(p["start_image"]) and os.path.exists(p["end_image"]) for p in old)):
        pairs = old
    else:
        pairs = build_pairs(rows)
        _atomic_json(pairs, V1 / "val_pairs.json")
    with open(V1 / "extra_captions.txt", "w") as fh:
        fh.write("\n".join(sorted({p["caption"] for p in pairs})) + "\n")
    caps_train = {r["caption"] for r in rows if r["split"] == "train" and r["text_cached"] == "1"}
    summ = {"windows_total": len(rows), "tagged": sum(1 for r in rows if r["caption"]),
            "cached": sum(1 for r in rows if r["text_cached"] == "1"),
            "qa_flagged_excluded": sum(1 for r in rows if r["qa_flagged"] == "1"),
            "metadata": {f"{s}_{t}": c for (s, t), c in sorted(counts.items())},
            "metadata_train": sum(c for (s, _), c in counts.items() if s == "train"),
            "metadata_val": sum(c for (s, _), c in counts.items() if s == "val"),
            "unique_captions_all": len({r["caption"] for r in rows if r["caption"]}),
            "unique_captions_train": len(caps_train),
            "videos": len({r["video_id"] for r in rows}),
            "transition_kinds": dict(Counter(r["transition_kind"] for r in rows if r["type"] == "gradual")),
            "pairs": dict(Counter(p["kind"] for p in pairs))}
    (PROJ / "results/T03").mkdir(parents=True, exist_ok=True)
    _atomic_json(summ, PROJ / "results/T03/metadata_summary.json")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
