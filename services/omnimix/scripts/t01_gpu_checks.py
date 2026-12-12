#!/usr/bin/env python
"""T01 step 3: V100 sanity checks for the main venv (GPU from CUDA_VISIBLE_DEVICES).

Checks: CUDA available, capability (7, 0) and sm_70 in the arch list; fp16 matmul
(4096^3) speed vs fp32; fp16 SDPA forward+backward under
``sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION)`` at 3,510 tokens x 24 heads x 128 head-dim
(Wan2.2-5B, 480x832, 33 frames) with a fp32 MATH-backend reference; that autocast picks
fp16 and nothing is bf16; an fp16-autocast forward of ``EditMixPlanner`` and
``TransitionCoupler`` (default ``OmniMixConfig``) on the GPU.

Writes ``results/T01_gpu_checks/{config,metrics,provenance}.json``. Times are in
milliseconds (median over ``--iters`` after warm-up); memory in GiB.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

PROJ = Path(os.environ.get("PROJ", Path(__file__).resolve().parents[1]))


def cuda_time_ms(fn: Callable[[], object], iters: int, warmup: int = 3) -> List[float]:
    """Run ``fn`` ``warmup + iters`` times; return per-iteration CUDA-event times in ms."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    out = []
    for _ in range(iters):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        out.append(a.elapsed_time(b))
    return out


def core_batch(cfg, B: int, Nb: int, Ns: int, device: torch.device) -> Dict[str, Dict[str, torch.Tensor]]:
    """Synthetic planner/coupler inputs with the layout used in tests/test_core.py."""
    from omnimix.core import EVENT_KINDS, SECTIONS, SHOT_TYPES, SOURCE_TYPES, gather_windows

    g = torch.Generator().manual_seed(0)
    bpm, ar = 128.0, torch.arange(Nb)
    beat, half = 60.0 / bpm, Nb // 2
    music = {
        "feat": torch.randn(B, Nb, cfg.music_feat_dim, generator=g),
        "section": torch.randint(0, len(SECTIONS), (B, Nb), generator=g),
        "key": torch.randint(0, cfg.n_keys, (B, Nb), generator=g),
        "beat_in_bar": (ar % cfg.beats_per_bar).expand(B, Nb).clone(),
        "bar_in_phrase": ((ar // cfg.beats_per_bar) % cfg.bars_per_phrase).expand(B, Nb).clone(),
        "log_bpm": torch.full((B, Nb), math.log(bpm / 120.0)),
        "energy": torch.rand(B, Nb, 3, generator=g),
        "time_sec": (ar * beat).expand(B, Nb).clone(),
        "track_id": (ar >= half).long().expand(B, Nb).clone(),
        "src_time_sec": (30.0 + (ar % half) * beat).expand(B, Nb).clone(),
        "valid": torch.ones(B, Nb, dtype=torch.bool),
    }
    anchored = torch.zeros(B, Ns, dtype=torch.bool)
    anchored[:, : Ns // 2] = True
    track = torch.full((B, Ns), -1, dtype=torch.long)
    track[:, : Ns // 4], track[:, Ns // 4: Ns // 2] = 0, 1
    t0 = 30.0 + torch.rand(B, Ns, generator=g) * half * beat * 0.6
    shots = {
        "feat": torch.randn(B, Ns, cfg.shot_feat_dim, generator=g),
        "shot_type": torch.randint(0, len(SHOT_TYPES), (B, Ns), generator=g),
        "source_type": torch.randint(0, len(SOURCE_TYPES), (B, Ns), generator=g),
        "quality": torch.rand(B, Ns, cfg.n_quality_feats, generator=g),
        "motion": torch.rand(B, Ns, 2, generator=g),
        "artist_visible": torch.rand(B, Ns, generator=g),
        "anchored": anchored, "track_id": track, "t_start": t0, "t_end": t0 + 8.0,
        "valid": torch.ones(B, Ns, dtype=torch.bool),
    }
    mv = lambda d: {k: v.to(device) for k, v in d.items()}
    return {"music": mv(music), "shots": mv(shots), "gather_windows": gather_windows, "EVENT_KINDS": EVENT_KINDS}


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=PROJ / "results" / "T01_gpu_checks")
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--tokens", type=int, default=3510)
    ap.add_argument("--heads", type=int, default=24)
    ap.add_argument("--head-dim", type=int, default=128)
    args = ap.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    m: Dict[str, object] = {}
    ok: Dict[str, bool] = {}

    # ---- device ---------------------------------------------------------------------------------
    ok["cuda_available"] = torch.cuda.is_available()
    if not ok["cuda_available"]:
        print("CUDA not available"); return 1
    dev = torch.device("cuda:0")
    cap = torch.cuda.get_device_capability(0)
    m["device"] = {"name": torch.cuda.get_device_name(0), "capability": list(cap),
                   "total_mem_gib": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2),
                   "arch_list": torch.cuda.get_arch_list(),
                   "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                   "is_bf16_supported(reported, not used)": torch.cuda.is_bf16_supported()}
    ok["capability_7_0"] = tuple(cap) == (7, 0)
    ok["sm_70_in_arch_list"] = "sm_70" in torch.cuda.get_arch_list()

    # ---- fp16 matmul ----------------------------------------------------------------------------
    n = 4096
    a16, b16 = torch.randn(n, n, device=dev, dtype=torch.float16), torch.randn(n, n, device=dev, dtype=torch.float16)
    t16 = statistics.median(cuda_time_ms(lambda: a16 @ b16, args.iters))
    a32, b32 = a16.float(), b16.float()
    t32 = statistics.median(cuda_time_ms(lambda: a32 @ b32, args.iters))
    c16 = a16 @ b16
    ok["fp16_matmul_finite"] = bool(torch.isfinite(c16).all())
    rel = float((c16.float() - a32 @ b32).norm() / (a32 @ b32).norm())
    m["matmul_4096"] = {"fp16_ms": round(t16, 3), "fp16_tflops": round(2 * n**3 / t16 / 1e9, 1),
                        "fp32_ms": round(t32, 3), "fp32_tflops": round(2 * n**3 / t32 / 1e9, 1),
                        "fp16_vs_fp32_rel_err": rel}
    ok["fp16_matmul_rel_err<1e-2"] = rel < 1e-2
    del a16, b16, a32, b32, c16

    # ---- SDPA efficient fwd+bwd -----------------------------------------------------------------
    B, H, L, D = 1, args.heads, args.tokens, args.head_dim
    q, k, v = (torch.randn(B, H, L, D, device=dev, dtype=torch.float16, requires_grad=True) for _ in range(3))
    go = torch.randn(B, H, L, D, device=dev, dtype=torch.float16)

    def fwd():
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            return F.scaled_dot_product_attention(q, k, v)

    def fwd_bwd():
        o = fwd()
        o.backward(go)
        return o

    torch.cuda.reset_peak_memory_stats()
    t_f = cuda_time_ms(fwd, args.iters)
    t_fb = cuda_time_ms(fwd_bwd, args.iters)
    q.grad = k.grad = v.grad = None
    o = fwd_bwd()
    grads = [q.grad, k.grad, v.grad]
    ok["sdpa_efficient_fwd_bwd_finite"] = bool(torch.isfinite(o).all()) and all(bool(torch.isfinite(g_).all()) for g_ in grads)
    # fp32 MATH reference for correctness
    qr, kr, vr = (t.detach().float().requires_grad_(True) for t in (q, k, v))
    with sdpa_kernel(SDPBackend.MATH):
        orf = F.scaled_dot_product_attention(qr, kr, vr)
    orf.backward(go.float())
    err_o = float((o.float() - orf).abs().max())
    err_dq = float((q.grad.float() - qr.grad).norm() / qr.grad.norm())
    # the efficient kernel must refuse nothing at this shape; also prove a forbidden backend errors
    try:
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            F.scaled_dot_product_attention(q.detach(), k.detach(), v.detach())
        flash_on_sm70 = "ran (unexpected)"
    except RuntimeError as e:
        flash_on_sm70 = "refused: " + str(e).splitlines()[0][:120]
    m["sdpa_efficient"] = {"shape_BHLD": [B, H, L, D], "dtype": "float16",
                           "fwd_ms_median": round(statistics.median(t_f), 2),
                           "fwd_bwd_ms_median": round(statistics.median(t_fb), 2),
                           "fwd_ms_all": [round(x, 2) for x in t_f], "fwd_bwd_ms_all": [round(x, 2) for x in t_fb],
                           "peak_alloc_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
                           "max_abs_err_out_vs_fp32_math": err_o, "rel_err_dq_vs_fp32_math": err_dq,
                           "flash_backend_on_sm70": flash_on_sm70}
    ok["sdpa_out_err<1e-2"] = err_o < 1e-2
    ok["sdpa_dq_rel_err<2e-2"] = err_dq < 2e-2
    del q, k, v, go, o, grads, qr, kr, vr, orf
    torch.cuda.empty_cache()

    # ---- autocast dtype / bf16 guard -------------------------------------------------------------
    with torch.autocast("cuda", dtype=torch.float16):
        x = torch.randn(8, 8, device=dev) @ torch.randn(8, 8, device=dev)
    m["autocast"] = {"default_cuda_autocast_dtype": str(torch.get_autocast_dtype("cuda")),
                     "matmul_dtype_under_fp16_autocast": str(x.dtype),
                     "default_dtype": str(torch.get_default_dtype())}
    ok["autocast_default_is_fp16"] = torch.get_autocast_dtype("cuda") == torch.float16
    ok["no_bf16_matmul"] = x.dtype == torch.float16

    # ---- omnimix.core on GPU (fp16 autocast) ----------------------------------------------------
    from omnimix.core import EditMixPlanner, OmniMixConfig, TransitionCoupler, count_params

    cfg = OmniMixConfig()
    planner = EditMixPlanner(cfg).to(dev).eval()
    coupler = TransitionCoupler(cfg).to(dev).eval()
    Bc, Nb, Ns = 2, 256, 32
    batch = core_batch(cfg, Bc, Nb, Ns, dev)
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16), sdpa_kernel(
            [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
        torch.cuda.synchronize(); t0 = time.time()
        out = planner(batch["music"], batch["shots"])
        torch.cuda.synchronize(); t_pl = (time.time() - t0) * 1e3
        gw = batch["gather_windows"]
        E, hw, d = 4, 8, cfg.d_model
        cen = torch.tensor([[40, 90, 150, 200]] * Bc, device=dev)
        wa, ra, oka = gw(out["music_tokens"], cen, hw, batch["music"]["valid"])
        wb, rb, okb = gw(out["music_tokens"], cen + 8, hw, batch["music"]["valid"])
        s_tok = out["shot_tokens"]
        gsel = lambda idx: torch.gather(s_tok, 1, idx[..., None].expand(-1, -1, d))
        o_sh = torch.randint(0, Ns - 1, (Bc, E), device=dev)
        i_sh = torch.randint(0, Ns - 1, (Bc, E), device=dev)
        side_v = torch.tensor([0, 1] + [0] * 4 + [1] * 4, device=dev)
        rel_v = torch.cat([torch.tensor([-0.5, 0.5]), torch.linspace(-2, -0.25, 4), torch.linspace(0.25, 2, 4)]).to(dev)
        ev = {
            "audio_ctx": torch.cat([wa, wb], 2),
            "audio_side": torch.cat([torch.zeros(Bc, E, 2 * hw), torch.ones(Bc, E, 2 * hw)], 2).long().to(dev),
            "audio_rel_beat": torch.cat([ra, rb], 2), "audio_valid": torch.cat([oka, okb], 2),
            "video_ctx": torch.cat([torch.stack([gsel(o_sh), gsel(i_sh)], 2),
                                    torch.randn(Bc, E, 8, d, device=dev)], 2),
            "video_side": side_v.expand(Bc, E, -1).clone(), "video_rel_time": rel_v.expand(Bc, E, -1).clone(),
            "video_valid": torch.ones(Bc, E, 10, dtype=torch.bool, device=dev),
            "kind": torch.randint(0, len(batch["EVENT_KINDS"]), (Bc, E), device=dev),
        }
        torch.cuda.synchronize(); t0 = time.time()
        cout = coupler(ev)
        torch.cuda.synchronize(); t_cp = (time.time() - t0) * 1e3
    fin = lambda d_: all(bool(torch.isfinite(t.float()).all()) for t in d_.values() if torch.is_tensor(t) and t.is_floating_point())
    out_dtypes = sorted({str(t.dtype) for dd in (out, cout) for t in dd.values() if torch.is_tensor(t) and t.is_floating_point()})
    m["omnimix_core_gpu"] = {"planner_params_M": round(count_params(planner) / 1e6, 2),
                             "coupler_params_M": round(count_params(coupler) / 1e6, 2),
                             "batch": {"B": Bc, "beats": Nb, "shots": Ns, "events": E},
                             "planner_fwd_ms_first_call": round(t_pl, 1), "coupler_fwd_ms_first_call": round(t_cp, 1),
                             "output_float_dtypes": out_dtypes,
                             "peak_alloc_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3)}
    ok["planner_fp16_forward_finite"] = fin(out)
    ok["coupler_fp16_forward_finite"] = fin(cout)
    ok["no_bf16_outputs"] = "torch.bfloat16" not in out_dtypes

    m["checks"] = ok
    m["all_passed"] = all(ok.values())
    prov = {"script": "scripts/t01_gpu_checks.py", "python": sys.version.split()[0], "torch": torch.__version__,
            "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(), "host": platform.node(),
            "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (args.out_dir / "config.json").write_text(json.dumps(vars(args) | {"out_dir": str(args.out_dir)}, indent=2))
    (args.out_dir / "metrics.json").write_text(json.dumps(m, indent=2))
    (args.out_dir / "provenance.json").write_text(json.dumps(prov, indent=2))
    print(json.dumps(m, indent=2))
    return 0 if m["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
