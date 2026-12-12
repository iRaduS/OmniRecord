#!/usr/bin/env python
"""T13: re-score ACE-Step LoRA candidates on T06's 60 held-out R3 windows with bridge loudness matching on.

Arms (``--arms``): ``lora`` = newest complete ``runs/ace_lora/ckpt_*`` (v1 final, step 13,103), ``lora_best`` =
``runs/ace_lora/best`` (v1 step 7,500), ``v2`` = ``runs/ace_lora_v2`` resolved like T12 (``best`` else newest ckpt).
Windows: ``results/T12_ace_eval_windows.json`` (frozen T06 windows). Same repaint request, seed 1234, 8 steps as T06.
Per window and arm: the repainted bridge region ``[s0, s1)`` is loudness-matched exactly as in the pipeline
(``omnimix.audio_bridge.match_loudness``: gain to the mean integrated LUFS of the 4 s ground-truth context on each
side, -1 dBTP limiter), then

- ``mrstft``: MR-STFT(matched bridge, ground-truth bridge) (``mrstft_raw``: before matching, for reference);
- ``lufs_dip``: ``audio_metrics.lufs_dip`` of the ground truth with ``[s0, s1)`` replaced by the matched bridge
  (pipeline view: generated bridge between the real context); ``lufs_dip_acectx``: same on ACE's own output
  (T06 view); ``gt_lufs_dip``: same on the ground truth;
- ``nan``: non-finite output (no base fallback here: the rule needs the arm's own NaN rate).

Rows are merged into ``results/T13_ace_rescore.csv`` (rows of arms not re-run are kept); ``omnimix.ace_choice`` applies
the pre-declared rule to it. The LoRA file signature (size, mtime) of each arm is stored so a changed file is not scored
with stale rows. Usage: ``python scripts/t13_ace_rescore.py --arms lora,lora_best [--max-gib 10]``.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

PROJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ / "scripts"))
CSV_PATH = PROJ / "results" / "T13_ace_rescore.csv"
FIELDS = ["wid", "arm", "ckpt", "lora_size", "lora_mtime", "seed", "steps", "mrstft", "mrstft_raw", "lufs_dip",
          "lufs_dip_acectx", "gt_lufs_dip", "gain_db", "tp_out_dbtp", "nan", "seconds", "ok", "error"]


def arm_ckpt(arm: str) -> Optional[Path]:
    """Checkpoint dir of an arm (see module docstring), or None."""
    from omnimix.ace_promotion import V1_ROOT, V2_ROOT, resolve_run
    if arm == "lora":
        cks = [p for p in V1_ROOT.glob("ckpt_*") if (p / "lora.safetensors").exists()]
        return max(cks, key=lambda p: int(p.name.split("_")[-1])) if cks else None
    if arm == "lora_best":
        return V1_ROOT / "best" if (V1_ROOT / "best" / "lora.safetensors").exists() else None
    if arm == "v2":
        return resolve_run(V2_ROOT)
    raise ValueError(arm)


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arms", default="lora,lora_best")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--max-gib", type=float, default=10.0)
    ap.add_argument("--max-wall-s", type=float, default=1200.0)
    ap.add_argument("--limit", type=int, default=0, help="first N windows only (smoke test)")
    ap.add_argument("--csv", type=Path, default=CSV_PATH)
    a = ap.parse_args(argv)
    t0 = time.time()
    import soundfile as sf
    import torch
    from safetensors.torch import load_file
    from eval_ace_lora import MIX_SR, set_lora_enabled, to_mix
    from eval_ace_lora_v2 import pinned_windows
    from omnimix.ace_lora import load_handler, load_lora, repaint
    from omnimix.ace_promotion import file_sig
    from omnimix.audio_bridge import CTX_S, match_loudness
    from omnimix.audio_metrics import lufs_dip, mrstft, nan_flag
    from omnimix.captions import audio_bridge_caption, audio_bridge_metas

    arms = {x: arm_ckpt(x) for x in a.arms.split(",") if x}
    missing = [k for k, v in arms.items() if v is None]
    arms = {k: v for k, v in arms.items() if v is not None}
    print(f"[t13_rescore] arms={ {k: str(v) for k, v in arms.items()} } missing={missing}", flush=True)
    if not arms:
        return 2
    wins = pinned_windows()
    if a.limit:
        wins = wins[: a.limit]
    h, hinfo = load_handler(a.max_gib)
    first = next(iter(arms.values()))
    load_lora(h.model.decoder, first)
    lparams = {n: p for n, p in h.model.decoder.named_parameters() if "lora_" in n}
    sets = {}
    for arm, ck in arms.items():
        sd = load_file(str(ck / "lora.safetensors"))
        if set(sd) != set(lparams):
            print(f"[t13_rescore] {arm}: LoRA keys differ ({len(sd)} vs {len(lparams)}) -> skipped", flush=True)
            continue
        sets[arm] = {n: sd[n].to(p.device, p.dtype) for n, p in lparams.items()}
    set_lora_enabled(h.model.decoder, True)
    sigs = {arm: file_sig(arms[arm]) for arm in sets}

    keep: List[Dict[str, Any]] = []
    if a.csv.exists():                                    # merge: keep rows of arms not re-run now
        keep = [r for r in csv.DictReader(open(a.csv)) if r["arm"] not in sets]
    rows: List[Dict[str, Any]] = []
    tmp = a.csv.with_suffix(".partial.csv")
    with open(tmp, "w", newline="") as f_csv:
        wr = csv.DictWriter(f_csv, fieldnames=FIELDS, extrasaction="ignore")
        wr.writeheader()
        for i, s in enumerate(wins):
            if time.time() - t0 > a.max_wall_s:
                print(f"[t13_rescore] wall-clock guard after {i} windows", flush=True)
                break
            wid = Path(s["audio_path"]).stem
            gt, _ = sf.read(s["audio_path"], dtype="float32", always_2d=True)
            gt = np.ascontiguousarray(gt.T)
            s0, s1 = float(s["repaint_start_s"]), float(s["repaint_end_s"])
            i0, i1 = int(round(s0 * MIX_SR)), int(round(s1 * MIX_SR))
            nc = int(round(CTX_S * MIX_SR))
            ctx = [gt[:, max(0, i0 - nc):i0], gt[:, i1:i1 + nc]]
            gt_dip = lufs_dip(gt, MIX_SR, s0, s1)["lufs_dip"]
            bpm_a = float(s["bpm"])
            bpm_b = float(s.get("bpm_y") or bpm_a)
            key_a, key_b = s.get("keyscale") or "", s.get("keyscale_y") or s.get("keyscale") or ""
            cap = audio_bridge_caption(bpm_a, key_a, bpm_b, key_b, s.get("genre") or "electronic")
            metas = audio_bridge_metas(bpm_a, key_a)
            for arm, sd in sets.items():
                with torch.no_grad():
                    for n, p in lparams.items():
                        p.copy_(sd[n])
                row: Dict[str, Any] = {"wid": wid, "arm": arm, "ckpt": str(arms[arm].relative_to(PROJ)),
                                       "lora_size": sigs[arm]["size"], "lora_mtime": sigs[arm]["mtime"],
                                       "seed": a.seed, "steps": a.steps, "gt_lufs_dip": gt_dip}
                try:
                    y48, info = repaint(h, s["audio_path"], s0, s1, cap, int(metas["bpm"]), metas["keyscale"],
                                        seed=a.seed, steps=a.steps)
                    row["seconds"] = info.get("seconds")
                    if y48 is None or nan_flag(y48):
                        row.update(nan=True, ok=False, error=str(info.get("error") or "non-finite output")[:200])
                    else:
                        y = to_mix(y48, gt.shape[1])
                        raw = y[:, i0:i1]
                        br, li = match_loudness(raw, ctx, MIX_SR)
                        row["nan"] = bool(nan_flag(br))
                        if not row["nan"]:
                            spl = gt.copy()
                            spl[:, i0:i1] = br
                            yac = y.copy()
                            yac[:, i0:i1] = br
                            row.update(mrstft=mrstft(br, gt[:, i0:i1], MIX_SR), mrstft_raw=mrstft(raw, gt[:, i0:i1], MIX_SR),
                                       lufs_dip=lufs_dip(spl, MIX_SR, s0, s1)["lufs_dip"],
                                       lufs_dip_acectx=lufs_dip(yac, MIX_SR, s0, s1)["lufs_dip"],
                                       gain_db=li.get("gain_db"), tp_out_dbtp=li.get("tp_out_dbtp"))
                        row["ok"] = not row["nan"] and bool(np.isfinite(row.get("mrstft", np.nan)))
                except Exception as e:  # noqa: BLE001 - record and continue
                    row.update(ok=False, nan=False, error=f"{type(e).__name__}: {e}"[:200])
                rows.append(row)
                wr.writerow(row)
                f_csv.flush()
            if i < 2 or (i + 1) % 10 == 0:
                print(f"[t13_rescore] {i + 1}/{len(wins)} " + " ".join(
                    f"{r['arm']}={r.get('mrstft')}" for r in rows[-len(sets):]) + f" t={time.time() - t0:.0f}s", flush=True)
    with open(a.csv, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(keep + rows)
    tmp.unlink(missing_ok=True)
    meta = {"arms": {k: str(v.relative_to(PROJ)) for k, v in arms.items() if k in sets}, "n_windows": len(wins),
            "rows": len(rows), "wall_s": time.time() - t0, "handler": hinfo, "seed": a.seed, "steps": a.steps,
            "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (a.csv.with_suffix(".meta.json")).write_text(json.dumps(meta, indent=1, default=str))
    try:                                                  # apply the rule right away (also done at resolution time)
        from omnimix.ace_choice import write_choice
        print(f"[t13_rescore] choice: {write_choice()['decision']}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"[t13_rescore] choice not written: {type(e).__name__}: {e}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
