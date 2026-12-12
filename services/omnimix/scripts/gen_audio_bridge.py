#!/usr/bin/env python
"""Generate a beat-aligned ACE-Step audio bridge between two tracks (T06; ``omnimix.audio_bridge``).

Tracks are audio paths or A1 item ids (``data/raw/a1/<id>.mp3`` with ``data/analysis/a1/<id>.npz``).
Seams: the bridge starts at downbeat ``--a-end-s`` of A and ends at downbeat ``--b-start-s`` of B
(defaults: the A downbeat nearest 60 % of A, the B downbeat nearest 30 s, from the analysis npz).
Tempo/key path: ``--bpm-a/--bpm-b/--key-a/--key-b`` or ``--edl-json`` (keys ``bars, bpm_a, bpm_b,
key_a, key_b, a_end_s, b_start_s``; CLI values override), else the analysis npz.
``--lora``: a checkpoint dir, ``latest`` (newest of runs/ace_lora, else runs/ace_lora_dryrun), ``best``
(``runs/ace_lora/best``, lowest held-out loss; base if absent) or ``none`` (base model). ``--both`` renders base and LoRA. Writes ``<out-dir>/bridge_<tag>.wav``
(bridge only, mix rate), ``preview_<tag>.wav`` (context + bridge + context) and ``bridges.json``.

Example: python scripts/gen_audio_bridge.py --a ia_TFN110_1 --b ia_MNF021_Eviru_Dibad--Altitud_Sur_0 --bars 8 --both
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

PROJ = Path(os.environ.get("PROJ", "/cluster/vol1/radutv/omni_records"))
MIX_SR = 44_100


def resolve_track(t: str) -> Tuple[Path, Optional[Dict[str, Any]]]:
    """(audio path, analysis dict or None) for an A1 id or a path."""
    p = Path(t)
    if not p.exists():
        p = PROJ / "data" / "raw" / "a1" / f"{t}.mp3"
    npz = PROJ / "data" / "analysis" / "a1" / f"{p.stem}.npz"
    ana = dict(np.load(npz, allow_pickle=True)) if npz.exists() else None
    return p, ana


def nearest_downbeat(ana: Optional[Dict[str, Any]], t: float, lo: float, hi: float) -> float:
    """Downbeat (s) nearest ``t`` within [lo, hi]; ``t`` itself if no analysis."""
    if ana is None or "downbeats" not in ana:
        return t
    db = np.asarray(ana["downbeats"], float)
    db = db[(db >= lo) & (db <= hi)]
    return float(db[np.argmin(np.abs(db - t))]) if len(db) else t


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--bars", type=int, default=None)
    ap.add_argument("--ctx-bars", type=int, default=8)
    ap.add_argument("--a-end-s", type=float, default=None)
    ap.add_argument("--b-start-s", type=float, default=None)
    ap.add_argument("--bpm-a", type=float, default=None)
    ap.add_argument("--bpm-b", type=float, default=None)
    ap.add_argument("--key-a", default=None)
    ap.add_argument("--key-b", default=None)
    ap.add_argument("--genre", default="electronic")
    ap.add_argument("--edl-json", default=None)
    ap.add_argument("--lora", default="latest")
    ap.add_argument("--both", action="store_true", help="render base and LoRA")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--out-dir", default=str(PROJ / "results" / "T06_bridge"))
    ap.add_argument("--max-gib", type=float, default=30.0)
    args = ap.parse_args(argv)
    import soundfile as sf
    from omnimix.audio_bridge import AudioBridgeGenerator, BridgeRequest, bridge_duration_s, to_json_row
    from omnimix.data.audio_io import load_audio
    from omnimix.data.music_utils import ace_keyscale

    edl: Dict[str, Any] = json.loads(Path(args.edl_json).read_text()) if args.edl_json else {}
    pa, ana_a = resolve_track(args.a)
    pb, ana_b = resolve_track(args.b)
    bpm_a = args.bpm_a or edl.get("bpm_a") or (float(ana_a["bpm"]) if ana_a is not None else 120.0)
    bpm_b = args.bpm_b or edl.get("bpm_b") or (float(ana_b["bpm"]) if ana_b is not None else bpm_a)
    key_a = args.key_a or edl.get("key_a") or (ace_keyscale(int(ana_a["key_idx"])) if ana_a is not None else "")
    key_b = args.key_b or edl.get("key_b") or (ace_keyscale(int(ana_b["key_idx"])) if ana_b is not None else "")
    bars = int(args.bars or edl.get("bars") or 8)
    ctx_a, ctx_b = args.ctx_bars * 240.0 / bpm_a, args.ctx_bars * 240.0 / bpm_b
    dur_a = float(ana_a["duration_s"]) if ana_a is not None else 0.0
    dur_b = float(ana_b["duration_s"]) if ana_b is not None else 0.0
    a_end = args.a_end_s if args.a_end_s is not None else edl.get("a_end_s")
    if a_end is None:
        a_end = nearest_downbeat(ana_a, 0.6 * dur_a, ctx_a, dur_a)
    b_start = args.b_start_s if args.b_start_s is not None else edl.get("b_start_s")
    if b_start is None:
        b_start = nearest_downbeat(ana_b, 30.0, 0.0, max(0.0, dur_b - ctx_b))
    tail_a = load_audio(pa, MIX_SR, mono=False, offset_s=max(0.0, a_end - ctx_a), duration_s=min(ctx_a, a_end))
    head_b = load_audio(pb, MIX_SR, mono=False, offset_s=b_start, duration_s=ctx_b)
    if tail_a.size == 0 or head_b.size == 0:
        print("[gen] could not decode the tracks", flush=True)
        return 2

    lora: Optional[str] = None
    if args.lora == "latest":
        from omnimix.ace_lora import latest_checkpoint
        for rd in (PROJ / "runs" / "ace_lora", PROJ / "runs" / "ace_lora_dryrun"):
            ck = latest_checkpoint(rd)
            if ck is not None:
                lora = str(ck)
                break
    elif args.lora == "best":
        b = PROJ / "runs" / "ace_lora" / "best"
        lora = str(b) if (b / "DONE").exists() else None
    elif args.lora not in ("none", ""):
        lora = args.lora
    gen = AudioBridgeGenerator(lora_ckpt=lora, max_gib=args.max_gib)
    req = BridgeRequest(tail_a=tail_a, head_b=head_b, sr=MIX_SR, n_bars=bars, bpm_a=bpm_a, bpm_b=bpm_b,
                        key_a=key_a, key_b=key_b, genre=args.genre, seed=args.seed, steps=args.steps)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    modes = [("base", False), ("lora", True)] if args.both else [("lora" if lora else "base", bool(lora))]
    rows = []
    for tag, use in modes:
        bridge, row = gen.generate(req, use_lora=use)
        full = row.pop("full_context", None)
        sf.write(str(out_dir / f"bridge_{tag}.wav"), bridge.T, MIX_SR, subtype="PCM_16")
        if full is not None:
            sf.write(str(out_dir / f"preview_{tag}.wav"), full.T, MIX_SR, subtype="PCM_16")
        r = to_json_row({"tag": tag, "track_a": str(pa.relative_to(PROJ)) if pa.is_relative_to(PROJ) else str(pa),
                         "track_b": str(pb.relative_to(PROJ)) if pb.is_relative_to(PROJ) else str(pb),
                         "a_end_s": a_end, "b_start_s": b_start, "out_wav": str((out_dir / f"bridge_{tag}.wav").relative_to(PROJ)),
                         "expected_bridge_s": bridge_duration_s(bars, bpm_a, bpm_b), **row,
                         "generator_load": gen.info, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
        rows.append(r)
        print(f"[gen] {json.dumps({k: r.get(k) for k in ('tag', 'lora', 'seconds', 'nan', 'bpm_measured', 'bpm_drift', 'bridge_s', 'fallback_to_base')})}", flush=True)
    (out_dir / "bridges.json").write_text(json.dumps(rows, indent=1))
    return 0 if all(not r.get("nan") for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
