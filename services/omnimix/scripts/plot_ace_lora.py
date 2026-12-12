#!/usr/bin/env python
"""T06 figures: LoRA training loss (+ held-out loss) and paired MR-STFT base vs LoRA.

Reads ``runs/ace_lora/{loss,val}.jsonl`` (else ``runs/ace_lora_dryrun``) and ``results/ace_lora_eval.csv``;
writes ``reports/figs/T06_ace_lora_loss.png`` and ``reports/figs/T06_ace_eval_mrstft.png`` (150 dpi).
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PROJ = Path(os.environ.get("PROJ", "/cluster/vol1/radutv/omni_records"))
FIGS = PROJ / "reports" / "figs"


def main() -> int:
    FIGS.mkdir(parents=True, exist_ok=True)
    run = PROJ / "runs" / "ace_lora"
    if not (run / "loss.jsonl").exists():
        run = PROJ / "runs" / "ace_lora_dryrun"
    rows = [json.loads(x) for x in (run / "loss.jsonl").read_text().splitlines() if x.strip()]
    st = [(r["step"], r["loss"]) for r in rows if r.get("loss") is not None]
    if st:
        s, l = np.array(st, float).T
        k = max(1, min(50, len(l) // 10))
        ema = np.convolve(l, np.ones(k) / k, mode="valid")
        fig, ax = plt.subplots(figsize=(7, 3.6))
        ax.plot(s, l, color="#9db4d0", lw=0.6, label="train loss (per step)")
        ax.plot(s[k - 1:], ema, color="#1f4e79", lw=1.6, label=f"train loss ({k}-step mean)")
        vp = run / "val.jsonl"
        if vp.exists():
            v = [json.loads(x) for x in vp.read_text().splitlines() if x.strip()]
            v = [(r["step"], r["val_loss"]) for r in v if r.get("val_loss") is not None]
            if v:
                vs, vl = np.array(v, float).T
                ax.plot(vs, vl, "o-", color="#c0504d", ms=4, lw=1.2, label="held-out loss (fixed noise)")
        ax.set_xlabel("optimizer step")
        ax.set_ylabel("repaint flow-matching loss")
        ax.set_title(f"ACE-Step 1.5 repaint LoRA ({run.name})")
        ax.grid(alpha=0.3)
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(FIGS / "T06_ace_lora_loss.png", dpi=150)
        plt.close(fig)
    cp = PROJ / "results" / "ace_lora_eval.csv"
    if cp.exists():
        rs = list(csv.DictReader(cp.open()))
        b = {r["wid"]: float(r["mrstft"]) for r in rs if r["model"] == "base" and r.get("mrstft")}
        lo = {r["wid"]: float(r["mrstft"]) for r in rs if r["model"] == "lora" and r.get("mrstft")}
        w = sorted(set(b) & set(lo))
        if w:
            x, y = np.array([b[i] for i in w]), np.array([lo[i] for i in w])
            fig, ax = plt.subplots(figsize=(4.2, 4.2))
            ax.scatter(x, y, s=14, color="#1f4e79", alpha=0.8)
            lim = [min(x.min(), y.min()) * 0.95, max(x.max(), y.max()) * 1.05]
            ax.plot(lim, lim, color="#888888", lw=1, ls="--")
            ax.set_xlim(lim)
            ax.set_ylim(lim)
            ax.set_xlabel("MR-STFT, base")
            ax.set_ylabel("MR-STFT, LoRA")
            ax.set_title(f"held-out bridges (n={len(w)}); below diagonal = LoRA better", fontsize=8)
            ax.grid(alpha=0.3)
            fig.tight_layout()
            fig.savefig(FIGS / "T06_ace_eval_mrstft.png", dpi=150)
            plt.close(fig)
    print("[plot] done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
