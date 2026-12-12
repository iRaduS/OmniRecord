#!/usr/bin/env python
"""T11 figures: training curves, evaluation metrics and the demo frame strip (CPU only, no GPU).

Run:  cd $PROJ && source env/activate.sh && timeout 600 python scripts/t11_figures.py

Writes (150 dpi PNG, matplotlib Agg):
  reports/figs/T11_curve_L1.png, T11_curve_L2.png, T11_curve_ace.png, T11_curve_planner_coupler.png,
  T11_curve_tagger.png, T11_bridge_metrics.png, T11_audio_metrics.png, T11_demo_strip.png
  results/T11/figures.json     every plotted / summarised number (strict JSON, no NaN)
  results/T11/provenance.json  input files with mtime/size, script path, versions
Extracted demo frames go to tmp/T11_frames/ (named by output frame index, so reruns reuse them).

Conventions: rolling means are trailing windows and only reported where the window is full; losses are
filtered to finite values; bootstrap CIs are percentile CIs (2000 resamples, numpy default_rng(0)).
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""          # CPU only
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "8"                         # <= 16 threads
_PROJ_ENV = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MPLCONFIGDIR", os.path.join(_PROJ_ENV, "cache", "matplotlib"))

import json  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from collections import defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PROJ = Path(_PROJ_ENV)
FIGS = PROJ / "reports" / "figs"
OUT = PROJ / "results" / "T11"
FRAMES = PROJ / "tmp" / "T11_frames"
DPI = 150
FPS = 24
N_BOOT = 2000
SEED = 0

# colourblind-safe palette, consistent per variant across figures
GREY, BLUE, ORANGE, GREEN = "#7f7f7f", "#1f77b4", "#ff7f0e", "#2ca02c"
OTHER, TRAIN_C = "#9467bd", "#4d4d4d"     # non-variant curves (planner/coupler/tagger)
COL: Dict[str, str] = {"base": GREY, "dsp": GREY, "l1": BLUE, "ace_base": BLUE, "l1_l2": ORANGE,
                       "ace_lora": ORANGE, "ace_lora_v2": GREEN, "lora_best": GREEN}

INPUTS: Dict[str, Path] = {}               # rel path -> abs path, for provenance


# ============================================================================== helpers
def track(p: Path) -> Path:
    """Register an input file for provenance; raise a clear error if missing."""
    if not p.is_file():
        raise FileNotFoundError(f"input missing: {p}")
    INPUTS[str(p.relative_to(PROJ))] = p
    return p


def read_jsonl(p: Path) -> List[Dict[str, Any]]:
    """Read a JSON-lines file (blank lines skipped; NaN tokens parse to float nan)."""
    rows = []
    with open(track(p)) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def is_finite(x: Any) -> bool:
    """True if ``x`` is a real finite number (bools excluded)."""
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def rolling_mean(y: np.ndarray, w: int) -> np.ndarray:
    """Trailing rolling mean over ``w`` samples; output length len(y) - w + 1 (full windows only)."""
    if len(y) < w:
        return np.array([], dtype=np.float64)
    c = np.cumsum(np.concatenate([[0.0], y.astype(np.float64)]))
    return (c[w:] - c[:-w]) / w


def fmean(y: Sequence[float]) -> Optional[float]:
    """Mean as a Python float, None if empty."""
    return float(np.mean(y)) if len(y) else None


def bootstrap_ci(x: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> List[float]:
    """Percentile bootstrap 95 % CI of the mean."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    m = x[idx].mean(axis=1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def style(ax: plt.Axes) -> None:
    """Light grid, no top/right spines."""
    ax.grid(True, alpha=0.3, linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def save(fig: plt.Figure, name: str) -> Path:
    """Save a figure as PNG at DPI into reports/figs and close it."""
    p = FIGS / name
    fig.savefig(p, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return p


def dedupe_finite(rows: Sequence[Dict[str, Any]], key: str = "loss") -> Tuple[np.ndarray, np.ndarray]:
    """(steps, values) sorted by step, keeping the first finite value per step."""
    d: Dict[int, float] = {}
    for r in rows:
        if "step" in r and is_finite(r.get(key)) and int(r["step"]) not in d:
            d[int(r["step"])] = float(r[key])
    s = np.array(sorted(d), dtype=np.int64)
    return s, np.array([d[k] for k in s], dtype=np.float64)


# ============================================================================== 1. L1
def fig_l1() -> Dict[str, Any]:
    """Video LoRA L1: per-step rank-mean loss + rolling-100."""
    files = sorted((PROJ / "runs" / "L1").glob("steps_rank*.jsonl"))
    if not files:
        raise FileNotFoundError("runs/L1/steps_rank*.jsonl not found")
    per: Dict[int, List[float]] = defaultdict(list)
    n_nonfinite = 0
    for f in files:
        for r in read_jsonl(f):
            if is_finite(r.get("loss")):
                per[int(r["step"])].append(float(r["loss"]))
            else:
                n_nonfinite += 1
    steps = np.array(sorted(per), dtype=np.int64)
    y = np.array([np.mean(per[s]) for s in steps])
    nr = np.array([len(per[s]) for s in steps])
    roll = rolling_mean(y, 100)
    i_min = int(np.argmin(roll))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(steps, y, color=BLUE, alpha=0.25, lw=0.6, label=f"per-step mean over {len(files)} ranks")
    ax.plot(steps[99:], roll, color=BLUE, lw=2.0, label="rolling mean (100 steps)")
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("flow-matching loss (MSE, unitless)")
    ax.set_title("Video LoRA L1 (Wan2.2-Fun-5B-InP): training loss")
    ax.legend(frameon=False)
    style(ax)
    save(fig, "T11_curve_L1.png")
    return {"n_steps": int(steps.max()), "n_ranks": len(files),
            "loss_first100_mean": fmean(y[:100]), "loss_last100_mean": fmean(y[-100:]),
            "loss_min_rolling100": float(roll[i_min]), "loss_min_rolling100_step": int(steps[99 + i_min]),
            "ranks_per_step_min": int(nr.min()), "ranks_per_step_max": int(nr.max()),
            "n_nonfinite_rank_rows": n_nonfinite}


# ============================================================================== 2. L2
def fig_l2() -> Dict[str, Any]:
    """Adapters L2: train loss, val L2 vs gate-0 L1, gate |mean| vs step."""
    rows = read_jsonl(PROJ / "runs" / "L2" / "steps.jsonl")
    val = read_jsonl(PROJ / "runs" / "L2" / "val.jsonl")
    ok = [r for r in rows if r.get("finite", True) is not False]
    s, y = dedupe_finite(ok, "loss")
    gs, g = dedupe_finite(rows, "gate_abs_mean")
    roll = rolling_mean(y, 100)
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.3))
    ax = axs[0]
    ax.plot(s, y, color=ORANGE, alpha=0.25, lw=0.6, label="per step")
    ax.plot(s[99:], roll, color=ORANGE, lw=2.0, label="rolling mean (100 steps)")
    ax.set(xlabel="optimizer step", ylabel="training loss (unitless)", title="a) L2 adapters: training loss")
    ax.legend(frameon=False)
    ax = axs[1]
    vs = [int(r["step"]) for r in val]
    ns = sorted({int(r["n"]) for r in val if "n" in r})
    ax.plot(vs, [r["val_loss_l2"] for r in val], "o-", color=ORANGE, label="L1+L2 (val_loss_l2)")
    ax.plot(vs, [r["val_loss_gate0_l1"] for r in val], "s--", color=BLUE, label="gates = 0, i.e. L1 (val_loss_gate0_l1)")
    ax.set(xlabel="optimizer step", ylabel="validation loss (unitless)",
           title=f"b) validation loss (n = {'/'.join(map(str, ns))} clips)")
    ax.legend(frameon=False, fontsize=8)
    ax = axs[2]
    ax.plot(gs, g, color=ORANGE, lw=1.2)
    ax.set(xlabel="optimizer step", ylabel="mean |gate| (unitless)", title="c) adapter gate magnitude")
    for a in axs:
        style(a)
    fig.tight_layout()
    save(fig, "T11_curve_L2.png")
    return {"n_steps": int(max(int(r["step"]) for r in rows)), "n_rows": len(rows),
            "n_nonfinite_rows": len(rows) - len(s),
            "loss_first100_mean": fmean(y[:100]), "loss_last100_mean": fmean(y[-100:]),
            "gate_abs_mean_last": float(g[-1]), "gate_abs_mean_last_step": int(gs[-1]),
            "val": [{k: r[k] for k in ("step", "val_loss_l2", "val_loss_gate0_l1", "n") if k in r} for r in val]}


# ============================================================================== 3. ACE
def ace_run(name: str) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray, List[Dict[str, Any]]]:
    """Summaries + (steps, loss) + val rows for one ACE-Step LoRA run directory."""
    d = PROJ / "runs" / name
    rows = read_jsonl(d / "loss.jsonl")
    ev = [r for r in rows if "event" in r]
    st = [r for r in rows if "event" not in r and "step" in r]
    s, y = dedupe_finite(st, "loss")
    n_steps = int(max(int(r["step"]) for r in st))
    val = [r for r in read_jsonl(d / "val.jsonl") if is_finite(r.get("val_loss"))]
    best = min(val, key=lambda r: r["val_loss"])
    final = max(val, key=lambda r: int(r["step"]))
    end = [r for r in ev if r.get("event") == "end"]
    summ = {"n_steps": n_steps, "train_loss_last200_mean": fmean(y[s > n_steps - 200]),
            "val_best_step": int(best["step"]), "val_best_loss": float(best["val_loss"]),
            "val_final_step": int(final["step"]), "val_final_loss": float(final["val_loss"]),
            "val_final_reason": final.get("reason"), "n_val": len(val),
            "n_step_lines": len(st), "n_unique_steps": int(len({int(r['step']) for r in st})),
            "n_step_lines_nonfinite_loss": int(sum(1 for r in st if not is_finite(r.get("loss")))),
            "n_skipped_true": int(sum(1 for r in st if r.get("skipped") is True)),
            "wall_s": float(end[-1]["wall_s"]) if end and is_finite(end[-1].get("wall_s")) else None}
    return summ, s, y, val


def fig_ace() -> Dict[str, Any]:
    """ACE-Step LoRA v1 vs v2: rolling-200 train loss and validation loss with best point."""
    out: Dict[str, Any] = {}
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.3))
    for key, name, col in (("v1", "ace_lora", ORANGE), ("v2", "ace_lora_v2", GREEN)):
        summ, s, y, val = ace_run(name)
        out[key] = summ
        roll = rolling_mean(y, 200)
        axs[0].plot(s[199:], roll, color=col, lw=1.6, label=f"{key} (runs/{name})")
        vs = [int(r["step"]) for r in val]
        axs[1].plot(vs, [r["val_loss"] for r in val], "o-", color=col, ms=3.5, lw=1.2, label=f"{key} (runs/{name})")
        axs[1].plot([summ["val_best_step"]], [summ["val_best_loss"]], marker="*", ms=15, color=col, mec="k",
                    mew=0.7, ls="none", label=f"{key} best: step {summ['val_best_step']}, {summ['val_best_loss']:.4f}")
    axs[0].set(xlabel="optimizer step", ylabel="training loss (unitless)",
               title="a) ACE-Step LoRA: training loss, rolling mean (200 steps)")
    axs[1].set(xlabel="optimizer step", ylabel="validation loss (unitless)", title="b) ACE-Step LoRA: validation loss")
    for a in axs:
        style(a)
        a.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    save(fig, "T11_curve_ace.png")
    return out


# ============================================================================== 4. planner / coupler
def pc_run(name: str) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Summaries + train rows + eval rows of runs/<name>/log.jsonl."""
    rows = read_jsonl(PROJ / "runs" / name / "log.jsonl")
    train = [r for r in rows if r.get("type") == "train" and is_finite(r.get("loss"))]
    evals = [r for r in rows if r.get("type") == "eval" and is_finite(r.get("val_total"))]
    stops = [r for r in rows if r.get("type") == "stop"]
    if not stops:
        raise ValueError(f"runs/{name}/log.jsonl has no stop line")
    stop = stops[-1]
    bv = float(stop["best_val_total"])
    hit = [int(e["step"]) for e in evals if math.isclose(float(e["val_total"]), bv, rel_tol=1e-9, abs_tol=1e-12)]
    summ = {"best_step": hit[0] if hit else None, "best_val_total": bv, "stop_step": int(stop["step"]),
            "stop_reason": stop.get("reason"), "train_s": float(stop["time_s"]), "n_evals": len(evals),
            "train_total_last": float(train[-1]["loss"]), "train_total_last_step": int(train[-1]["step"]),
            "n_train_records": len(train)}
    return summ, train, evals


def fig_planner_coupler() -> Dict[str, Any]:
    """Planner (T05 run + deployed T12 focal run) and coupler: train batch loss (left axis) and val total
    (right axis) vs step, dashed/dotted line at each run's best step."""
    import filecmp
    out: Dict[str, Any] = {}
    fig, axs = plt.subplots(1, 2, figsize=(15, 4.8))
    # (panel, json key, run dir, label, train colour, val colour, marker, best-line style)
    runs = [(0, "planner", "planner", "T05", TRAIN_C, OTHER, "s", "--"),
            (0, "planner_focal", "planner_t12_focal", "T12 focal (deployed)", "#c49c94", "#8c564b", "^", ":"),
            (1, "coupler", "coupler", "coupler", TRAIN_C, OTHER, "s", "--")]
    twins = {0: axs[0].twinx(), 1: axs[1].twinx()}
    handles: Dict[int, List[Any]] = {0: [], 1: []}
    for p, key, name, lab, ctr, cval, mk, ls in runs:
        summ, train, evals = pc_run(name)
        out[key] = summ
        ax, ax2 = axs[p], twins[p]
        srcs = "/".join(sorted({str(r.get("src")) for r in train if r.get("src") is not None}))
        h1, = ax.plot([r["step"] for r in train], [r["loss"] for r in train], "o", color=ctr, ms=3.5, alpha=0.85,
                      label=f"{lab}: train loss, batch weighted total (sources alternate: {srcs})")
        h2, = ax2.plot([e["step"] for e in evals], [e["val_total"] for e in evals], mk + "-", color=cval, ms=4,
                       lw=1.2, label=f"{lab}: val total (sum over val sources)")
        handles[p] += [h1, h2]
        if summ["best_step"] is not None:
            handles[p].append(ax.axvline(summ["best_step"], color=cval, ls=ls, lw=1.1,
                                         label=f"{lab}: best step {summ['best_step']} "
                                               f"(val {summ['best_val_total']:.3f}), stop {summ['stop_step']}"))
    a, b = PROJ / "runs" / "planner" / "best.pt", PROJ / "runs" / "planner_t12_focal" / "best.pt"
    if a.is_file() and b.is_file():
        out["planner_focal"]["best_pt_identical_to_runs_planner_best_pt"] = bool(filecmp.cmp(a, b, shallow=False))
    for p, title in ((0, "planner: T05 run vs T12 focal retrain (deployed)"), (1, "coupler")):
        ax = axs[p]
        ax.set_xlabel("optimizer step")
        ax.set_ylabel("train loss (unitless)", color=TRAIN_C)
        twins[p].set_ylabel("val total loss (unitless)", color=OTHER)
        ax.set_title(title if p == 0 else
                     f"coupler: early stop at step {out['coupler']['stop_step']} ({out['coupler']['train_s']:.0f} s)")
        style(ax)
        twins[p].spines["top"].set_visible(False)
        ax.legend(handles=handles[p], frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.13),
                  ncol=1)
    fig.tight_layout()
    save(fig, "T11_curve_planner_coupler.png")
    return out


# ============================================================================== 5. tagger
def fig_tagger() -> Dict[str, Any]:
    """Qwen3-VL tagger LoRA: loss on log-y, raw + rolling-50."""
    rows = read_jsonl(PROJ / "runs" / "tagger" / "train_log.jsonl")
    pos = [r for r in rows if is_finite(r.get("loss")) and r["loss"] > 0]
    s, y = dedupe_finite(pos, "loss")
    roll = rolling_mean(y, 50)
    wall = [r["wall_min"] for r in rows if is_finite(r.get("wall_min"))]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(s, y, color=OTHER, alpha=0.3, lw=0.6, label="per step")
    ax.plot(s[49:], roll, color=OTHER, lw=2.0, label="rolling mean (50 steps)")
    ax.set_yscale("log")
    ax.set(xlabel="optimizer step", ylabel="training loss (cross-entropy, nats/token, log scale)",
           title="Qwen3-VL-8B tagger LoRA: training loss")
    ax.legend(frameon=False)
    style(ax)
    save(fig, "T11_curve_tagger.png")
    return {"n_steps": int(max(int(r["step"]) for r in rows)), "n_rows": len(rows),
            "n_rows_nonpositive_or_nonfinite": len(rows) - len(pos),
            "loss_first50_mean": fmean(y[:50]), "loss_last50_mean": fmean(y[-50:]),
            "wall_min_last": float(wall[-1]) if wall else None}


# ============================================================================== 6/7. bar charts
def bars(ax: plt.Axes, labels: Sequence[str], cols: Sequence[str], stats: Sequence[Dict[str, Any]]) -> None:
    """Bars = mean, error bars = 95 % CI (skipped where the CI is missing)."""
    x = np.arange(len(labels))
    m = [s["mean"] for s in stats]
    ax.bar(x, m, color=cols, width=0.65, edgecolor="none")
    for i, s in enumerate(stats):
        ci = s.get("ci95")
        if ci and all(is_finite(c) for c in ci):
            ax.errorbar(i, s["mean"], yerr=[[s["mean"] - ci[0]], [ci[1] - s["mean"]]], color="k", capsize=4, lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    style(ax)
    ax.grid(False, axis="x")


def n_label(stats: Sequence[Dict[str, Any]]) -> str:
    """'n = 100' or 'n = a/b/c' if the per-bar n differ."""
    ns = [int(s["n"]) for s in stats]
    return f"n = {ns[0]}" if len(set(ns)) == 1 else "n = " + "/".join(map(str, ns))


def fig_bridge_metrics() -> Dict[str, Any]:
    """Video-bridge metrics, base vs L1 vs L1+L2, 2x3 small multiples."""
    d = json.load(open(track(PROJ / "results" / "eval_bridges_summary.json")))
    var = [("base", "base"), ("l1", "L1"), ("l1_l2", "L1+L2")]
    mets = [("endpoint_lpips", "endpoint LPIPS", "↓", "LPIPS (unitless)"),
            ("endpoint_lpips_last", "endpoint LPIPS, last frame", "↓", "LPIPS (unitless)"),
            ("endpoint_psnr_last", "endpoint PSNR, last frame", "↑", "PSNR (dB)"),
            ("gt_lpips", "LPIPS vs ground truth", "↓", "LPIPS (unitless)"),
            ("gt_ssim", "SSIM vs ground truth", "↑", "SSIM (unitless)"),
            ("flicker", "flicker", "↓", "mean |frame diff| (pixel units)")]
    out: Dict[str, Any] = {"source": "results/eval_bridges_summary.json", "variants": {v: lab for v, lab in var}}
    fig, axs = plt.subplots(2, 3, figsize=(12, 7))
    for ax, (k, title, arrow, ylab) in zip(axs.flat, mets):
        stats = [d["metrics"][v][k] for v, _ in var]
        bars(ax, [lab for _, lab in var], [COL[v] for v, _ in var], stats)
        ax.set_title(f"{title} ({arrow})\n{n_label(stats)} bridges, 95 % CI", fontsize=9)
        ax.set_ylabel(ylab, fontsize=8)
        out[k] = {v: {"mean": float(s["mean"]), "ci95": [float(c) for c in s["ci95"]], "n": int(s["n"])}
                  for (v, _), s in zip(var, stats)}
    fig.suptitle("Generated video bridges: base vs L1 vs L1+L2 (bars = mean, whiskers = 95 % CI)", fontsize=11)
    fig.tight_layout()
    save(fig, "T11_bridge_metrics.png")
    return out


def r3_mrstft() -> Tuple[Dict[str, Any], Dict[str, str]]:
    """Per-arm mean MR-STFT + bootstrap CI from results/ace_lora_eval.csv (finite, ok rows only)."""
    import csv
    rows = list(csv.DictReader(open(track(PROJ / "results" / "ace_lora_eval.csv"))))
    out: Dict[str, Any] = {}
    ckpt: Dict[str, str] = {}
    for arm in ("base", "lora", "lora_best"):
        rr = [r for r in rows if r["model"] == arm]
        vals = []
        for r in rr:
            try:
                v = float(r["mrstft"])
            except ValueError:
                continue
            if math.isfinite(v) and r.get("ok") == "True":
                vals.append(v)
        x = np.array(vals, dtype=np.float64)
        ckpt[arm] = sorted({r["ckpt"] for r in rr})[0] if rr else ""
        out[arm] = {"mean": float(x.mean()), "ci95": bootstrap_ci(x), "n": int(len(x)),
                    "n_rows": len(rr), "n_excluded": len(rr) - int(len(x)), "ckpt": ckpt[arm]}
    return out, ckpt


def fig_audio_metrics() -> Dict[str, Any]:
    """A: held-out pair metrics (dsp / ace_base / ace_lora); B: R3 MR-STFT base / LoRA final / LoRA best."""
    d = json.load(open(track(PROJ / "results" / "eval_audio_summary.json")))
    var = [("dsp", "DSP"), ("ace_base", "ACE base"), ("ace_lora", "ACE LoRA")]
    mets = [("downbeat_hit", "downbeat hit", "↑", "share of seams (0-1)"),
            ("bpm_drift", "BPM drift", "↓", "BPM"),
            ("lufs_dip", "loudness dip", "", "LU (= dB)"),
            ("low_collision_db", "low-end collision", "↓", "dB")]
    hp: Dict[str, Any] = {}
    fig = plt.figure(figsize=(15, 8))
    gs = fig.add_gridspec(2, 4, hspace=0.55, wspace=0.4)
    for j, (k, title, arrow, ylab) in enumerate(mets):
        ax = fig.add_subplot(gs[0, j])
        stats = [d["groups"]["heldout_pairs/" + v][k] for v, _ in var]
        bars(ax, [lab for _, lab in var], [COL[v] for v, _ in var], stats)
        ax.set_title(f"A{j + 1}) {title}{' (' + arrow + ')' if arrow else ''}\n{n_label(stats)} pairs, 95 % CI",
                     fontsize=9)
        ax.set_ylabel(ylab, fontsize=8)
        hp[k] = {v: {"mean": float(s["mean"]), "n": int(s["n"]),
                     "ci95": [float(c) for c in s["ci95"]] if s.get("ci95") else None} for (v, _), s in zip(var, stats)}
    r3, ckpt = r3_mrstft()
    ax = fig.add_subplot(gs[1, 1:3])
    arms = [("base", "ACE base", BLUE), ("lora", f"LoRA final\n({ckpt['lora']})", ORANGE),
            ("lora_best", f"LoRA best\n({ckpt['lora_best']})", GREEN)]
    stats = [r3[a] for a, _, _ in arms]
    bars(ax, [lab for _, lab, _ in arms], [c for _, _, c in arms], stats)
    ax.set_title(f"B) ACE R3 held-out windows: MR-STFT distance (↓)\n{n_label(stats)} windows, "
                 f"bootstrap 95 % CI ({N_BOOT} resamples)", fontsize=9)
    ax.set_ylabel("MR-STFT loss (unitless)", fontsize=8)
    fig.suptitle("Audio transitions: held-out pairs (A) and ACE-Step R3 reconstruction (B)", fontsize=11)
    save(fig, "T11_audio_metrics.png")
    return {"heldout_pairs": hp, "heldout_source": "results/eval_audio_summary.json",
            "r3_mrstft": r3, "r3_source": "results/ace_lora_eval.csv",
            "r3_bootstrap": {"n_resamples": N_BOOT, "rng": "numpy.random.default_rng(0)", "ci": "percentile 2.5/97.5"}}


# ============================================================================== 8. demo strip
def ffmpeg_frame(mp4: Path, n: int, out: Path) -> Path:
    """Extract output frame index ``n`` (0-based, 24 fps) as a 320-px-wide PNG; seek half a frame early so
    the first frame with pts >= t is exactly frame n. Reuses an existing non-empty file."""
    if out.is_file() and out.stat().st_size > 0:
        return out
    t = (n - 0.5) / FPS
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-threads", "4", "-ss", f"{t:.6f}", "-i", str(mp4),
           "-frames:v", "1", "-vf", "scale=320:-1", str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if r.returncode != 0 or not out.is_file() or out.stat().st_size == 0:
        raise RuntimeError(f"ffmpeg failed for frame {n}: {r.stderr[-400:]}")
    return out


def raw_frames(cmd_tail: List[str], mp4: Path, n_frames: int, pre: Optional[List[str]] = None) -> np.ndarray:
    """Decode frames as rgb24 raw arrays at 320x176 (for the seek check)."""
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-threads", "4"] + (pre or []) + ["-i", str(mp4)] + cmd_tail + \
          ["-frames:v", str(n_frames), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    r = subprocess.run(cmd, capture_output=True, timeout=300)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg raw decode failed: {r.stderr[-400:]!r}")
    a = np.frombuffer(r.stdout, dtype=np.uint8)
    return a.reshape(-1, 176, 320, 3)


def seek_check(mp4: Path, n: int) -> Dict[str, Any]:
    """Compare the -ss extraction of frame n with exact select-by-index decodes of frames n-1, n, n+1."""
    a = raw_frames(["-vf", "scale=320:-1"], mp4, 1, pre=["-ss", f"{(n - 0.5) / FPS:.6f}"])[0].astype(np.int16)
    ref = raw_frames(["-vf", f"select='between(n\\,{n - 1}\\,{n + 1})',scale=320:-1", "-vsync", "0"], mp4, 3)
    diffs = {str(n - 1 + i): float(np.abs(a - ref[i].astype(np.int16)).mean()) for i in range(len(ref))}
    best = min(diffs, key=diffs.get)
    return {"frame": n, "mean_abs_diff_vs_select": diffs, "matches_frame": int(best),
            "exact": bool(int(best) == n and diffs[str(n)] == 0.0)}


def bridge_geometry(edl: Dict[str, Any]) -> Tuple[Dict[int, Dict[str, int]], str]:
    """Cut geometry {cut: {C, D, a, b}} from the renderer's own ``timeline`` (fallback: same documented rule)."""
    try:
        sys.path.insert(0, str(PROJ / "src"))
        from omnimix.pipeline.bridges import timeline
        tl = timeline(edl, "generated")
        return ({int(c["index"]): {k: int(c[k]) for k in ("C", "D", "a", "b")} | {"render": c["render"]}
                 for c in tl["cuts"]}, "omnimix.pipeline.bridges.timeline")
    except Exception as e:  # noqa: BLE001
        print(f"[warn] timeline import failed ({e}); using documented rule", file=sys.stderr)
        out = {}
        for i, s in enumerate(edl["shots"][:-1]):
            tr = s["transition_out"]
            if tr["type"] == "generated_bridge":
                D = int(tr["bridge_frames"])
                out[i] = {"C": int(round(s["t_out_s"] * FPS)), "D": D, "a": D // 2, "b": D - D // 2,
                          "render": "generated"}
        return out, "fallback rule C=round(t_out_s*24), [C-D//2, C-D//2+D)"


def fig_demo_strip() -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Before / during / after frames around each generated bridge of the final demo."""
    base = PROJ / "renders" / "final" / "full"
    mp4 = track(base / "aftermovie.mp4")
    edl = json.load(open(track(base / "edl.json")))
    plan = json.load(open(track(base / "plan_debug.json")))
    geo, geo_src = bridge_geometry(edl)
    drawn = {int(c["cut"]): c for c in plan["video_render"]["cuts"]}
    pol = {int(b["cut"]): b for b in plan["bridge_policy"]["bridges"]}
    FRAMES.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    for i, c in enumerate(edl["cuts"]):
        if c.get("transition") != "generated_bridge":
            continue
        g = geo[i]
        dr = drawn.get(i, {})
        first = g["C"] - g["a"]
        last = first + g["D"] - 1
        fr = [first - 12, first + (g["D"] - 1) // 2, last + 12]
        files = [ffmpeg_frame(mp4, n, FRAMES / f"cut{i:03d}_f{n:05d}.png") for n in fr]
        rows.append({"cut": i, "time_s": float(c["time_s"]), "frames": fr,
                     "bridge_first_frame": first, "bridge_last_frame": last, "bridge_frames": g["D"],
                     "cut_frame": g["C"], "drawn": dr.get("drawn"), "drawn_frames": dr.get("frames"),
                     "end_blend": dr.get("end_blend"),
                     "clip_a": pol.get(i, {}).get("clip_a"), "clip_b": pol.get(i, {}).get("clip_b"),
                     "frame_files": [str(f.relative_to(PROJ)) for f in files]})
    fig, axs = plt.subplots(len(rows), 3, figsize=(11.5, 1.95 * len(rows)), squeeze=False)
    heads = ["before (bridge start − 12 frames)", "during (bridge middle frame)", "after (bridge end + 12 frames)"]
    for r_i, row in enumerate(rows):
        for c_i, (n, f) in enumerate(zip(row["frames"], row["frame_files"])):
            ax = axs[r_i, c_i]
            ax.imshow(plt.imread(PROJ / f))
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_linewidth(0.4)
            ax.set_xlabel(f"frame {n} ({n / FPS:.2f} s)", fontsize=7, labelpad=2)
            if r_i == 0:
                ax.set_title(heads[c_i], fontsize=9)
        axs[r_i, 0].set_ylabel(f"cut {row['cut']} @ {row['time_s']:.2f} s\n{row['clip_a']} →\n{row['clip_b']}",
                               rotation=0, ha="right", va="center", fontsize=8, labelpad=8)
    fig.suptitle("Final demo (renders/final/full/aftermovie.mp4, 1280×704, 24 fps): generated bridges", fontsize=10)
    fig.tight_layout()
    save(fig, "T11_demo_strip.png")
    meta = {"video": "renders/final/full/aftermovie.mp4", "fps": FPS, "geometry_source": geo_src,
            "placement": "bridge of cut i occupies output frames [C - D//2, C - D//2 + D), C = round(t_out_s(shot i)*24)",
            "frames_written": plan["video_render"].get("frames_written"),
            "frames_planned": plan["video_render"].get("frames_planned"),
            "seek_check": seek_check(mp4, rows[0]["frames"][1]) if rows else None}
    return rows, meta


# ============================================================================== main
def provenance(errors: Dict[str, str]) -> Dict[str, Any]:
    """Input files with mtime/size, script, versions."""
    def ver(cmd: List[str]) -> str:
        try:
            return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout.splitlines()[0].strip()
        except Exception:  # noqa: BLE001
            return "unknown"
    return {"script": str(Path(__file__).resolve().relative_to(PROJ)),
            "command": "source env/activate.sh && python scripts/t11_figures.py",
            "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "git_head": ver(["git", "-C", str(PROJ), "rev-parse", "HEAD"]),
            "python": platform.python_version(), "numpy": np.__version__, "matplotlib": matplotlib.__version__,
            "ffmpeg": ver(["ffmpeg", "-version"]),
            "inputs": [{"path": k, "mtime": p.stat().st_mtime,
                        "mtime_iso": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(p.stat().st_mtime)),
                        "size_bytes": p.stat().st_size} for k, p in sorted(INPUTS.items())],
            "errors": errors}


def main() -> int:
    """Build all figures, write figures.json + provenance.json, verify outputs."""
    FIGS.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    res: Dict[str, Any] = {}
    errors: Dict[str, str] = {}
    jobs: List[Tuple[str, Callable[[], Any]]] = [
        ("L1", fig_l1), ("L2", fig_l2), ("ace", fig_ace), ("planner_coupler", fig_planner_coupler),
        ("tagger", fig_tagger), ("bridge_metrics", fig_bridge_metrics), ("audio_metrics", fig_audio_metrics),
        ("demo_strip", fig_demo_strip)]
    for key, fn in jobs:
        try:
            v = fn()
            if key == "planner_coupler":
                res.update(v)
            elif key == "demo_strip":
                res["demo_strip"], res["demo_strip_meta"] = v
            else:
                res[key] = v
        except Exception as e:  # noqa: BLE001
            errors[key] = f"{type(e).__name__}: {e}"
            traceback.print_exc(limit=3)
    res["meta"] = {"script": "scripts/t11_figures.py", "dpi": DPI,
                   "rolling": "trailing mean, full windows only", "loss_filter": "finite values, first per step",
                   "errors": errors}
    (OUT / "figures.json").write_text(json.dumps(res, indent=1, allow_nan=False))   # raises on NaN/Inf
    (OUT / "provenance.json").write_text(json.dumps(provenance(errors), indent=1, allow_nan=False))
    pngs = ["T11_curve_L1.png", "T11_curve_L2.png", "T11_curve_ace.png", "T11_curve_planner_coupler.png",
            "T11_curve_tagger.png", "T11_bridge_metrics.png", "T11_audio_metrics.png", "T11_demo_strip.png"]
    bad = [p for p in pngs if not (FIGS / p).is_file() or (FIGS / p).stat().st_size == 0]
    need = ["L1", "L2", "ace", "planner", "planner_focal", "coupler", "tagger", "bridge_metrics", "audio_metrics",
            "demo_strip"]
    missing = [k for k in need if k not in res]
    print(f"pngs ok: {len(pngs) - len(bad)}/{len(pngs)} {bad or ''}; keys missing: {missing or 'none'}; "
          f"errors: {errors or 'none'}")
    return 1 if (bad or missing or errors) else 0


if __name__ == "__main__":
    sys.exit(main())
