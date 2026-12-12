"""Video bridges with the L2 adapters (task T08): Wan2.2-Fun-5B-InP + L1 LoRA (merged) + gated cross-attention
adapters conditioned on coupler video tokens and beat-local MERT tokens.

Same CLI and outputs as ``scripts/gen_bridges.py`` (``--pairs``/``--start-image``, ``--lora``, ``--out`` ...) plus
``--adapters runs/L2/checkpoint-N`` (dir with ``l2_weights.pt``). Without ``--adapters`` (or if the checkpoint is
missing) it runs ``gen_bridges.py`` unchanged, i.e. the L1 fallback.

Conditioning per pair (first match wins; recorded as ``cond_mode`` in ``bridges.jsonl``):
1. ``"l2_sample_id"``: a row of ``data/l2/index.csv`` -> coupler event (shots + soundtrack beats) through the
   checkpoint's coupler, and that row's 8 MERT per-beat tokens from ``data/l2/music_tokens.npz`` (training layout).
2. ``"l2_cond": {"music_npz": <analysis npz with beats + mert>, "t_start_s": s, "coupler_tokens": <.npy (8,512)>?}``:
   8 per-beat MERT tokens around the bridge centre (``core.gather_windows``), times relative to ``t_start_s``;
   coupler tokens if given, else masked.
3. pipeline pairs ``cutNNN`` (``omnimix render`` bridge stage): music + coupler condition from the run's
   ``edl.json`` (playing track's per-beat MERT around the cut) -> ``cond_mode = "edl"``.
4. nothing: every condition token masked (adapters see only their null key) -> ``cond_mode = "none"``.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ / "src"))
sys.path.insert(0, str(PROJ / "src" / "third_party" / "VideoX-Fun"))


def _gen_bridges():
    spec = importlib.util.spec_from_file_location("gen_bridges", PROJ / "scripts" / "gen_bridges.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def parse(argv: List[str] | None = None) -> Tuple[argparse.Namespace, List[str]]:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--adapters", type=Path, default=None)
    ap.add_argument("--l2-index", type=Path, default=PROJ / "data" / "l2" / "index.csv")
    ap.add_argument("--l2-music", type=Path, default=PROJ / "data" / "l2" / "music_tokens.npz")
    ap.add_argument("--gate-scale", type=float, default=1.0, help="multiply tanh(gate) (0 = L1 behaviour)")
    return ap.parse_known_args(argv)


def pair_condition(p: Dict[str, Any], coupler, dev, cache: Dict[str, Any], n_frames: int):
    """-> (video_tokens (1,8,512), video_valid (1,8), music (1,M,1024), time (1,M), valid (1,M), mode)."""
    import numpy as np
    import pandas as pd
    import torch
    z = (torch.zeros(1, 8, 512, device=dev), torch.zeros(1, 8, dtype=torch.bool, device=dev),
         torch.zeros(1, 8, 1024, device=dev), torch.zeros(1, 8, device=dev), torch.zeros(1, 8, dtype=torch.bool, device=dev))
    if p.get("l2_sample_id"):
        from omnimix import t05
        from omnimix.l2.data import collate, L2Dataset
        if "ds" not in cache:
            t05.use_snapshot()
            idx = pd.read_csv(cache["index"])
            split = idx.set_index("sample_id").split.get(p["l2_sample_id"], "val")
            cache["ds"] = L2Dataset(split, cache["index"], cache["music"])
        d = cache["ds"]
        i = int(np.flatnonzero(d.rows.sample_id.to_numpy() == p["l2_sample_id"])[0])
        it = d[i]
        b = collate([it])
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            vt = coupler(t05.to_device(b["event"], dev))["video_tokens"][:, 0].float()
        return (vt, torch.ones(1, vt.shape[1], dtype=torch.bool, device=dev), b["music"].to(dev),
                b["music_time"].to(dev), b["music_valid"].to(dev), "l2_sample_id")
    c = p.get("l2_cond")
    if c and c.get("music_npz"):
        from omnimix.core import gather_windows
        f = np.load(c["music_npz"])
        beats, mert = f["beats"].astype(np.float32), f["mert"].astype(np.float32)
        t0 = float(c["t_start_s"])
        ctr = int(np.argmin(np.abs(beats - (t0 + (n_frames - 1) / 48.0))))
        win, _, ok = gather_windows(torch.from_numpy(mert)[None], torch.tensor([[ctr]]), 4)
        tw, _, _ = gather_windows(torch.from_numpy(beats)[None, :, None], torch.tensor([[ctr]]), 4)
        vt, vv = z[0], z[1]
        if c.get("coupler_tokens"):
            vt = torch.from_numpy(np.load(c["coupler_tokens"]).astype(np.float32)).reshape(1, 8, 512).to(dev)
            vv = torch.ones(1, 8, dtype=torch.bool, device=dev)
        return (vt, vv, win[:, 0].to(dev), (tw[:, 0, :, 0] - t0).to(dev), ok[:, 0].to(dev), "l2_cond")
    if cache.get("edl") and re.fullmatch(r"cut\d+", str(p.get("pair_id", ""))):
        try:
            r = edl_condition(p, coupler, dev, cache, n_frames)
        except Exception as e:  # noqa: BLE001  conditioning must never cost the bridge itself
            print(f"[gen_bridges_l2] edl condition failed for {p['pair_id']}: {e!r} -> cond none", flush=True)
            r = None
        if r is not None:
            return r
    return z + ("none",)


def find_edl(pairs_path: Path | None) -> Dict[str, Any] | None:
    """``<out>/edl.json`` of an ``omnimix render`` run whose bridge stage wrote ``<out>/work/bridges/pairs*.json``."""
    if pairs_path is None:
        return None
    for d in list(Path(pairs_path).resolve().parents)[:4]:
        if (d / "edl.json").exists():
            return json.loads((d / "edl.json").read_text())
    return None


def edl_condition(p: Dict[str, Any], coupler, dev, cache: Dict[str, Any], n_frames: int):
    """Pipeline bridge ``cutNNN`` -> music + coupler condition from the run's EDL (mode ``edl``).

    The bridge is centred on EDL cut NNN (mix time ``time_s``); the EDL beat nearest to it gives the playing track
    and its source beat; 8 per-beat MERT tokens of that track's analysis (c-4 .. c+3) with times relative to the
    bridge's first frame. Coupler: an event with that track's beats c-16 .. c+15 and no shot features (pipeline clips
    are not in the R5 bank; the MHA null key keeps it finite).
    """
    import numpy as np
    import torch
    import omnimix.data.datasets as ds
    from omnimix import t05
    from omnimix.core import gather_windows
    from omnimix.l2.data import _blank_item
    edl = cache["edl"]
    i = int(re.fullmatch(r"cut(\d+)", p["pair_id"]).group(1))
    if i >= len(edl.get("cuts", [])) or not edl.get("beats"):
        return None
    t_cut = float(edl["cuts"][i]["time_s"])
    bt = edl["beats"]                                    # columnar: time_s, downbeat, track, src_beat
    j = int(np.argmin(np.abs(np.asarray(bt["time_s"], np.float64) - t_cut)))
    eb = {k: bt[k][j] for k in ("time_s", "track", "src_beat")}
    tr_ = edl["tracks"][int(eb["track"])]
    f = Path(tr_["analysis"])
    if not f.exists():
        return None
    npz = np.load(f)
    beats, mert = npz["beats"].astype(np.float32), npz["mert"].astype(np.float32)
    c = int(eb["src_beat"])
    t_local_cut = float(beats[min(max(c, 0), len(beats) - 1)]) + (t_cut - float(eb["time_s"]))
    t0 = t_local_cut - (n_frames - 1) / 48.0
    win, _, ok = gather_windows(torch.from_numpy(mert)[None], torch.tensor([[c]]), 4)
    tw, _, _ = gather_windows(torch.from_numpy(beats)[None, :, None], torch.tensor([[c]]), 4)
    store = cache.setdefault(("store", str(f.parent.parent)), ds.AnalysisStore(root=f.parent.parent))
    bank = cache.setdefault("bank", ds.ShotBank(ds.DATA / "r5"))
    it = _blank_item(bank, "", "", p["pair_id"], 16)
    it["audio"] = store.music(f.parent.name, f.stem, c + np.arange(-16, 16))
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        vt = coupler(t05.to_device(ds.collate_coupler([it]), dev))["video_tokens"][:, 0].float()
    return (vt, torch.ones(1, vt.shape[1], dtype=torch.bool, device=dev), win[:, 0].to(dev),
            (tw[:, 0, :, 0] - t0).to(dev), ok[:, 0].to(dev), "edl")


def main(argv: List[str] | None = None) -> int:
    ex, rest = parse(argv)
    gb = _gen_bridges()
    if ex.adapters is None or not (ex.adapters / "l2_weights.pt").exists():
        print(f"[gen_bridges_l2] no L2 checkpoint at {ex.adapters} -> L1 fallback (gen_bridges.py)", flush=True)
        return gb.main(rest)
    a = gb.parse_args(rest)
    os.environ.setdefault("VIDEOX_ATTENTION_TYPE", "SDPA")
    import numpy as np
    import torch
    from diffusers import FlowMatchEulerDiscreteScheduler
    from PIL import Image
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from videox_fun.models import AutoTokenizer
    from videox_fun.pipeline import Wan2_2FunInpaintPipeline
    from videox_fun.utils import filter_kwargs, get_image_to_video_latent, save_videos_grid
    from omegaconf import OmegaConf

    from omnimix.captions import NEGATIVE_PROMPT
    from omnimix.l2.host import load_host, load_l2
    from omnimix.patches.videox_t5_cache import TextEncoderStub, install_prompt_cache

    pairs = gb.load_pairs(a)
    a.out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda:0")
    foreign = gb.foreign_processes_on_gpu0()
    cap = a.mem_cap_gib or (11.0 if foreign else 0.0)
    if cap:
        torch.cuda.set_per_process_memory_fraction(min(1.0, cap / (torch.cuda.get_device_properties(0).total_memory / 2**30)), 0)
    dt = torch.float16
    t0 = time.time()
    want = list(dict.fromkeys([p["caption"] for p in pairs] + [NEGATIVE_PROMPT]))
    ent = torch.load(a.t5_cache, map_location="cpu", weights_only=False)["entries"]
    missing = [c for c in want if c not in ent]
    if missing:   # keep this script T5-free: unknown prompts -> L1 script handles encoding
        raise SystemExit(f"[gen_bridges_l2] prompts missing from the fp32 umT5 cache: {missing[:3]}")
    cache = {(c, 512): ent[c]["emb"].float() for c in want}
    del ent
    tr, vae, cfg = load_host(dev, a.lora, a.model_dir, a.lora_weight)
    tak = cfg["transformer_additional_kwargs"]
    tokenizer = AutoTokenizer.from_pretrained(os.path.join(str(a.model_dir), cfg["text_encoder_kwargs"].get("tokenizer_subpath", "tokenizer")))
    sched = FlowMatchEulerDiscreteScheduler(**filter_kwargs(FlowMatchEulerDiscreteScheduler,
                                                             OmegaConf.to_container(cfg["scheduler_kwargs"])))
    pipe = Wan2_2FunInpaintPipeline(transformer=tr, transformer_2=None, vae=vae, tokenizer=tokenizer,
                                    text_encoder=TextEncoderStub(dt, "cpu"), scheduler=sched)
    install_prompt_cache(pipe, cache, dt, dev)
    cond, coupler, meta = load_l2(ex.adapters, dev)
    if ex.gate_scale != 1.0:
        for ad in cond.adapters:
            ad.gate.data = torch.atanh((torch.tanh(ad.gate.data) * ex.gate_scale).clamp(-0.999, 0.999))
    cond.attach(tr.blocks)
    _fwd = tr.forward

    def _fwd_eff(*x: Any, **kw: Any):
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            return _fwd(*x, **kw)
    tr.forward = _fwd_eff
    load_s = round(time.time() - t0, 1)
    tcr = vae.config.temporal_compression_ratio
    n_frames = int((a.frames - 1) // tcr * tcr) + 1
    n_lat = (n_frames - 1) // tcr + 1
    tpf = (a.height // 16 // 2) * (a.width // 16 // 2)
    ccache = {"index": ex.l2_index, "music": ex.l2_music, "edl": find_edl(a.pairs)}
    ok_all = True
    with open(a.out / "bridges.jsonl", "a") as log:
        for p in pairs:
            torch.cuda.reset_peak_memory_stats()
            vt, vv, mu, mt, mv, mode = pair_condition(p, coupler, dev, ccache, n_frames)
            with torch.no_grad():
                cond.set_cond(vt, vv, mu, mt, mv, n_lat, tpf)
                vid, mask, _ = get_image_to_video_latent(p["start_image"], p["end_image"], video_length=n_frames,
                                                         sample_size=[a.height, a.width])
                gen = torch.Generator(device=dev).manual_seed(a.seed)
                torch.cuda.synchronize()
                t1 = time.time()
                out = pipe(p["caption"], num_frames=n_frames, negative_prompt=NEGATIVE_PROMPT, height=a.height,
                           width=a.width, generator=gen, guidance_scale=a.guidance, num_inference_steps=a.steps,
                           boundary=tak.get("boundary", 0.900), video=vid, mask_video=mask, shift=a.shift).videos
                torch.cuda.synchronize()
                secs = time.time() - t1
            v = out.float()
            nonfinite = int((~torch.isfinite(v)).sum())
            fr = v[0].permute(1, 2, 3, 0).clamp(0, 1).numpy()
            luma = fr.mean(axis=(1, 2, 3))
            r0 = np.asarray(Image.open(p["start_image"]).convert("RGB").resize((a.width, a.height)), np.float32) / 255
            r1 = np.asarray(Image.open(p["end_image"]).convert("RGB").resize((a.width, a.height)), np.float32) / 255

            def psnr(x: np.ndarray, y: np.ndarray) -> float:
                return float(10 * np.log10(1.0 / max(float(((x - y) ** 2).mean()), 1e-10)))
            mp4 = a.out / f"{p['pair_id']}.mp4"
            save_videos_grid(out, str(mp4), fps=a.fps)
            Image.fromarray((fr[0] * 255).astype(np.uint8)).save(a.out / f"{p['pair_id']}_first.png")
            Image.fromarray((fr[-1] * 255).astype(np.uint8)).save(a.out / f"{p['pair_id']}_last.png")
            row = {"pair_id": p["pair_id"], "kind": p.get("kind"), "caption": p["caption"], "mp4": str(mp4),
                   "lora": str(a.lora) if a.lora else None, "lora_weight": a.lora_weight if a.lora else 0.0,
                   "adapters": str(ex.adapters), "adapter_step": meta.get("step"), "gate_scale": ex.gate_scale,
                   "gates_abs_mean": float(np.mean(np.abs(cond.gates()))), "cond_mode": mode,
                   "music_valid": int(mv.sum()), "seed": a.seed, "steps": a.steps, "guidance": a.guidance,
                   "frames": n_frames, "height": a.height, "width": a.width, "seconds": round(secs, 2),
                   "peak_mem_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                   "nonfinite": nonfinite, "black_frames": int((luma < 0.02).sum()),
                   "has_nan": nonfinite > 0, "has_black": bool((luma < 0.02).any()),
                   "psnr_first_db": round(psnr(fr[0], r0), 2), "psnr_last_db": round(psnr(fr[-1], r1), 2),
                   "load_seconds": load_s, "mem_cap_gib": cap or None, "foreign_pids": foreign}
            ok_all &= (nonfinite == 0 and row["black_frames"] == 0)
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(json.dumps({k: row[k] for k in ("pair_id", "cond_mode", "seconds", "peak_mem_gib", "nonfinite",
                                                   "black_frames", "psnr_first_db", "psnr_last_db")}), flush=True)
    cond.detach()
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
