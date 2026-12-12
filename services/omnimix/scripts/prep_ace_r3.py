#!/usr/bin/env python
"""Cache ACE-Step repaint conditioning for R3 windows (T06): ``cache/ace_r3/<split>/<wid>.pt``.

For every window of ``data/r3/<split>.json`` the normal ACE-Step repaint request (caption from
``omnimix.captions.audio_bridge_caption``, repaint range = the R3 middle) is run up to diffusion and
the DiT conditioning is stored (``omnimix.ace_lora.capture_condition``). Resumable: existing files
are skipped, files are written atomically (tmp + rename). Stops cleanly after ``--max-seconds``.

Usage: python scripts/prep_ace_r3.py --split train [--limit N] [--max-seconds S]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

PROJ = Path(os.environ.get("PROJ", "/cluster/vol1/radutv/omni_records"))
OUT_ROOT = PROJ / "cache" / "ace_r3"


def load_samples(split: str, retries: int = 5) -> List[Dict[str, Any]]:
    """Samples of ``data/r3/<split>.json`` (retries if T04's builder is rewriting the file)."""
    path = PROJ / "data" / "r3" / f"{split}.json"
    for i in range(retries):
        try:
            d = json.loads(path.read_text())
            return list(d["samples"] if isinstance(d, dict) else d)
        except (json.JSONDecodeError, OSError):
            time.sleep(5 * (i + 1))
    raise RuntimeError(f"cannot read {path}")


def sample_request(s: Dict[str, Any]) -> Dict[str, Any]:
    """Repaint request fields of an R3 sample (caption via the shared template)."""
    from omnimix.captions import audio_bridge_caption, audio_bridge_metas
    bpm_a = float(s.get("bpm") or 120.0)
    bpm_b = float(s.get("bpm_y") or bpm_a)
    key_a, key_b = s.get("keyscale") or "", s.get("keyscale_y") or s.get("keyscale") or ""
    metas = audio_bridge_metas(bpm_a, key_a)
    return {"src_path": s["audio_path"], "s0": float(s["repaint_start_s"]), "s1": float(s["repaint_end_s"]),
            "caption": audio_bridge_caption(bpm_a, key_a, bpm_b, key_b, s.get("genre") or "electronic"),
            "bpm": int(metas["bpm"]), "keyscale": metas["keyscale"]}


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--split", default="train", choices=["train", "val"])
    ap.add_argument("--limit", type=int, default=0, help="max windows to process (0 = all)")
    ap.add_argument("--max-seconds", type=float, default=0.0, help="wall-clock budget (0 = none)")
    ap.add_argument("--max-gib", type=float, default=30.0)
    ap.add_argument("--n-eval", type=int, default=60, help="val: exclude the first N evaluation windows")
    args = ap.parse_args(argv)
    import torch
    from omnimix.ace_lora import capture_condition, load_handler

    t_start = time.time()
    out_dir = OUT_ROOT / args.split
    out_dir.mkdir(parents=True, exist_ok=True)
    samples = sorted(load_samples(args.split), key=lambda s: Path(s["audio_path"]).stem)
    if args.split == "val":  # the val-loss windows must not overlap the evaluation windows
        from omnimix.ace_lora import select_eval_windows
        ev = {Path(s["audio_path"]).stem for s in select_eval_windows(args.n_eval)}
        samples = [s for s in samples if Path(s["audio_path"]).stem not in ev]
    todo = [s for s in samples if not (out_dir / f"{Path(s['audio_path']).stem}.pt").exists()]
    if args.limit:
        todo = todo[:args.limit]
    print(f"[prep] split={args.split} samples={len(samples)} todo={len(todo)}", flush=True)
    if not todo:
        return 0
    h, info = load_handler(args.max_gib)
    print(f"[prep] handler {info}", flush=True)
    n_ok = n_fail = 0
    for i, s in enumerate(todo):
        if args.max_seconds and time.time() - t_start > args.max_seconds:
            print(f"[prep] time budget reached after {i} windows", flush=True)
            break
        wid = Path(s["audio_path"]).stem
        try:
            req = sample_request(s)
            cond = capture_condition(h, **req)
            cond["meta"] = {"wid": wid, **req, "kind": s.get("kind"), "source_track": s.get("source_track"),
                            "bpm_y": s.get("bpm_y"), "keyscale_y": s.get("keyscale_y"), "tier": s.get("tier"),
                            "n_frames": int(cond["target_latents"].shape[0]),
                            "n_repaint": int(cond["repaint_mask"].sum())}
            tmp = out_dir / f".{wid}.pt.tmp"
            torch.save(cond, tmp)
            os.replace(tmp, out_dir / f"{wid}.pt")
            n_ok += 1
        except Exception as e:  # noqa: BLE001 - one bad window must not stop the stage
            n_fail += 1
            print(f"[prep] FAIL {wid}: {type(e).__name__}: {e}", flush=True)
        if (i + 1) % 25 == 0:
            print(f"[prep] {i + 1}/{len(todo)} ok={n_ok} fail={n_fail} {time.time() - t_start:.0f}s", flush=True)
    print(f"[prep] done ok={n_ok} fail={n_fail} seconds={time.time() - t_start:.1f}", flush=True)
    return 0 if n_ok or not todo else 1


if __name__ == "__main__":
    sys.exit(main())
