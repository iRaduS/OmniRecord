#!/usr/bin/env python
"""T05 -> T08: export the trained coupler's video-condition tokens for the L2 gated adapters.

For every V1 bridge window (``data/v1/windows.csv``: the L1/L2 training and validation clips) the coupler runs
as for an R7 real cut (kind ``video_cut``): audio = the edit soundtrack's 32 beats around the window centre
(MusicTokenizer on the per-beat analysis, i.e. ``gather_windows(music_tokens, centre_beat, 16)``), video = the
outgoing / incoming shot (``shot_a`` / ``shot_b``, R5 bank SigLIP 2 features), boundary frames masked (as in
training). Output ``data/coupler_tokens/v1_windows.npz`` (+ ``.json`` sidecar):
  window_id (N,) str, video_id (N,) str, split (N,) str, valid (N,) bool (False: no soundtrack analysis),
  center_s (N,) float32 window centre in the source video (s), center_beat (N,) int,
  video_tokens (N, 8, 512) fp16, audio_tokens (N, 8, 512) fp16, z_video / z_audio (N, 256) fp16,
  impact (N, 64) fp16 sigmoid curve over the 32-beat window, fx_curves (N, 4, 64) fp16, vtrans_logits (N, 8) fp16.
See docs/ADAPTER_INTERFACE.md.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from omnimix import t05
import omnimix.data.datasets as ds
from omnimix.core import FX_CONTROLS

P = 64


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--coupler", default="runs/coupler/best.pt")
    ap.add_argument("--windows", default="data/v1/windows.csv")
    ap.add_argument("--out", default="data/coupler_tokens/v1_windows.npz")
    ap.add_argument("--batch", type=int, default=256)
    a = ap.parse_args()
    t0 = time.time()
    t05.use_snapshot()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = t05.load_coupler(Path(a.coupler), str(dev))
    store, bank = ds.AnalysisStore(), ds.ShotBank(ds.DATA / "r5")
    win = pd.read_csv(a.windows)
    N, h = len(win), 16
    out = {k: np.zeros(s, np.float16) for k, s in
           (("video_tokens", (N, 8, 512)), ("audio_tokens", (N, 8, 512)), ("z_video", (N, 256)), ("z_audio", (N, 256)),
            ("impact", (N, P)), ("fx_curves", (N, len(FX_CONTROLS), P)), ("vtrans_logits", (N, 8)))}
    valid = np.zeros(N, bool)
    centre_beat = np.full(N, -1, np.int64)
    centre_s = ((win.t_start_s + win.t_end_s) / 2).to_numpy(np.float32)
    items = []
    for i, r in enumerate(win.itertuples()):
        f = ds.DATA / "analysis" / "e" / f"{r.video_id}.npz"
        if not f.exists():
            continue
        beats = store.get("e", r.video_id)["beats"]
        if len(beats) < 4:
            continue
        c = int(np.argmin(np.abs(beats - centre_s[i])))
        centre_beat[i], valid[i] = c, True
        items.append((i, t05.cut_event_item(store, bank, r.video_id, c, r.shot_a, r.shot_b, r.window_id, h)))
    with torch.no_grad():
        for s in range(0, len(items), a.batch):
            chunk = items[s:s + a.batch]
            b = t05.to_device(ds.collate_coupler([it for _, it in chunk]), dev)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                o = model(b)
            idx = [i for i, _ in chunk]
            out["video_tokens"][idx] = o["video_tokens"][:, 0].float().cpu().numpy()
            out["audio_tokens"][idx] = o["audio_tokens"][:, 0].float().cpu().numpy()
            out["z_video"][idx] = o["z_video"][:, 0].cpu().numpy()
            out["z_audio"][idx] = o["z_audio"][:, 0].cpu().numpy()
            out["impact"][idx] = torch.sigmoid(o["impact_logits"][:, 0]).cpu().numpy()
            out["fx_curves"][idx] = o["fx_curves"][:, 0].cpu().numpy()
            out["vtrans_logits"][idx] = o["vtrans_logits"][:, 0].cpu().numpy()
    finite = all(np.isfinite(v.astype(np.float32)).all() for v in out.values())
    p = Path(a.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.stem + ".tmp.npz")
    np.savez(tmp, window_id=win.window_id.to_numpy(str), video_id=win.video_id.to_numpy(str),
             split=win.split.to_numpy(str), valid=valid, center_s=centre_s, center_beat=centre_beat, **out)
    tmp.replace(p)
    meta = {"coupler": a.coupler, "windows": a.windows, "n": N, "n_valid": int(valid.sum()), "all_finite": bool(finite),
            "kind": "video_cut", "audio_window_beats": 2 * h, "frames": "masked (as in R7-real training)",
            "time_s": round(time.time() - t0, 1), "created": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    p.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))


if __name__ == "__main__":
    sys.exit(main())
