#!/usr/bin/env python
"""T05 held-out evaluation of the learned planner / coupler vs the rule baseline (SPEC section 7).

Held-out = manifest ``val`` split of the T05 data snapshot (by edit for E / R4 / R5-real / R7-real, by track for
A1 / R1 / R5-synthetic / R7-synthetic). Metrics:
  planner (R5 val episodes, real and synthetic, and R4 val edits):
    cut beat-hit rate (+-70 ms, decoded cuts vs the analysis beat grid), cut F1 vs the target cuts (+-1 beat),
    shot-choice accuracy / top-3 (teacher-forced: target shot on screen at each beat, among available shots),
    decoded shot accuracy, video-transition accuracy at target cuts;
  coupler (R7 synthetic val events; windows shifted by a fixed per-event jitter, and centred as in T04):
    technique / length / video-transition accuracy, automation L1, FX L1, impact error (beats, vs the true
    impact), impact -> nearest-downbeat distance (beats), audio<->video retrieval top-1 / top-5 (z_audio, z_video);
  coupler (R7 real val cut groups): sync accuracy (true audio offset ranked first among its +-1-4-beat shifted /
    swapped negatives), retrieval top-1 / top-5 among all val cuts.
The rule baseline is ``omnimix.rules`` (no embeddings: its retrieval / sync numbers are chance level).
Writes ``results/planner_coupler_eval.csv`` and ``results/T05_eval/{config,metrics,provenance}.json``, plus the
training-curve figure ``reports/figs/T05_training_curves.png``.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from omnimix import t05
import omnimix.data.datasets as ds
from omnimix.core import IGNORE, MIX_LENGTHS_BARS, decode_edit, beat_hit_rate, impact_alignment_error
from omnimix.rules import RuleConfig, CutGrammar, rule_decode, rule_shot_scores, cut_transition, rule_transition, VT

P = 64


def parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--planner", default="runs/planner/best.pt")
    ap.add_argument("--coupler", default="runs/coupler/best.pt")
    ap.add_argument("--csv", default="results/planner_coupler_eval.csv")
    ap.add_argument("--exp", default="results/T05_eval")
    ap.add_argument("--fig", default="reports/figs/T05_training_curves.png")
    ap.add_argument("--jitter", type=int, default=4)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-real-groups", type=int, default=0, help="0 = all val cut groups")
    return ap.parse_args()


def match_f1(pred, tgt, tol=1):
    """Greedy one-to-one matching of beat indices within +-tol -> (precision, recall, f1, tp, n_pred, n_tgt)."""
    pred, tgt = sorted(pred), sorted(tgt)
    used, tp = set(), 0
    for p in pred:
        best = None
        for j, t in enumerate(tgt):
            if j not in used and abs(t - p) <= tol and (best is None or abs(t - p) < abs(tgt[best] - p)):
                best = j
        if best is not None:
            used.add(best)
            tp += 1
    return tp, len(pred), len(tgt)


class Acc:
    """Running sums of named metrics."""

    def __init__(self):
        self.s, self.n = defaultdict(float), defaultdict(int)

    def add(self, k, v, n=1):
        self.s[k] += float(v)
        self.n[k] += n

    def mean(self, k):
        return self.s[k] / self.n[k] if self.n[k] else float("nan")


@torch.no_grad()
def eval_planner(model, loader, store, grammar, dev, kind_filter=None):
    acc = {"learned": Acc(), "rules": Acc()}
    rcfg = RuleConfig()
    for b in loader:
        keep = list(range(len(b["ids"])))
        bd = t05.to_device(b, dev)
        with torch.autocast("cuda", dtype=torch.float16):
            out = model(bd["music"], bd["shots"])
        out = {k: v.float() if v.is_floating_point() else v for k, v in out.items()}
        seg_l = decode_edit(out, bd["beat_valid"])
        seg_r = rule_decode(b, rcfg, grammar)
        tg = b["targets"]
        avail = out["avail"].cpu().numpy()
        logits = out["shot_logits"].cpu().numpy()
        vlog = out["vtrans_logits"].cpu().numpy()
        for i in keep:
            nb = int(b["beat_valid"][i].sum())
            beats_src = b["music"]["src_time_sec"][i, :nb].numpy().astype(np.float64)
            tcut = [j for j in range(1, nb) if tg["cut"][i, j] > 0.5]
            shot_t = tg["shot"][i, :nb].numpy()
            vt_t = tg["vtrans"][i, :nb].numpy()
            mus = {k: b["music"][k][i, :nb].numpy() for k in ("section", "beat_in_bar", "bar_in_phrase")}
            sh = {k: v[i].numpy() for k, v in b["shots"].items()}
            # teacher-forced history for the rule shot scores
            hist, prev = [], []
            for j in range(nb):
                prev.append(list(hist))
                s = int(shot_t[j])
                if s >= 0 and (not hist or hist[-1] != s):
                    hist = [h for h in hist if h != s] + [s]
            rs = rule_shot_scores({"section": mus["section"]}, sh, avail[i, :nb], prev, rcfg)
            u = sh["feat"] / (np.linalg.norm(sh["feat"], axis=-1, keepdims=True) + 1e-6)
            for name, segs, scores in (("learned", seg_l[i], logits[i, :nb]), ("rules", seg_r[i], rs)):
                a = acc[name]
                cuts = [s[0] for s in segs[1:]]
                if cuts:
                    a.add("beat_hit", beat_hit_rate(beats_src[cuts], beats_src) * len(cuts), len(cuts))
                tp, npred, ntg = match_f1(cuts, tcut)
                a.add("cut_tp", tp), a.add("cut_npred", npred), a.add("cut_ntgt", ntg)
                dec = np.full(nb, -1)
                for s0, s1, sh_i, _ in segs:
                    dec[s0:s1] = sh_i
                ok = (shot_t >= 0) & (shot_t < avail.shape[2])
                ok &= np.array([avail[i, j, shot_t[j]] if ok[j] else False for j in range(nb)])
                if ok.any():
                    top = np.argsort(-scores[ok], axis=1)[:, :3]
                    a.add("shot_top1", (top[:, 0] == shot_t[ok]).sum(), int(ok.sum()))
                    a.add("shot_top3", (top == shot_t[ok][:, None]).any(1).sum(), int(ok.sum()))
                    a.add("shot_decoded", (dec[ok] == shot_t[ok]).sum(), int(ok.sum()))
                    a.add("chance_top1", (1.0 / avail[i, np.nonzero(ok)[0]].sum(1)).sum(), int(ok.sum()))
            # video transition at the target cuts (teacher-forced cut position)
            for j in tcut:
                if vt_t[j] == IGNORE:
                    continue
                acc["learned"].add("vtrans", int(vlog[i, j].argmax() == vt_t[j]))
                s_out, s_in = int(shot_t[j - 1]), int(shot_t[j])
                cos = float(u[s_out] @ u[s_in]) if s_out >= 0 and s_in >= 0 else 0.0
                vt_r = VT[cut_transition(mus["section"], mus["beat_in_bar"], mus["bar_in_phrase"], j, cos, 10 ** 6, rcfg)]
                acc["rules"].add("vtrans", int(vt_r == vt_t[j]))
                acc["learned"].add("vtrans_hard_share", int(vt_t[j] == VT["hard_cut"]))
    res = {}
    for name, a in acc.items():
        p = a.s["cut_tp"] / max(a.s["cut_npred"], 1)
        r = a.s["cut_tp"] / max(a.s["cut_ntgt"], 1)
        res[name] = {"cut_beat_hit_70ms": a.mean("beat_hit"), "cut_precision_1beat": p, "cut_recall_1beat": r,
                     "cut_f1_1beat": 2 * p * r / max(p + r, 1e-9), "shot_top1": a.mean("shot_top1"),
                     "shot_top3": a.mean("shot_top3"), "shot_decoded_acc": a.mean("shot_decoded"),
                     "vtrans_acc_at_cuts": a.mean("vtrans"), "n_shot_beats": a.n["shot_top1"],
                     "n_cuts_target": int(a.s["cut_ntgt"]), "n_cuts_pred": int(a.s["cut_npred"]),
                     "chance_shot_top1": a.mean("chance_top1")}
    res["learned"]["majority_vtrans_share"] = acc["learned"].mean("vtrans_hard_share")
    return res


def _ana_cache():
    cache = {}

    def get(item):
        if item not in cache:
            z = np.load(ds.ROOT / "data" / "analysis" / "a1" / f"{item}.npz")
            cache[item] = {"drop_beats": z["drop_beats"], "beat_in_bar": z["beat_in_bar"], "key": int(z["key_idx"]),
                           "bpm": float(z["bpm"])}
        return cache[item]
    return get


@torch.no_grad()
def eval_coupler_synth(model, dset, dev, store):
    """dset: JitterCouplerDataset('synth', 'val') -> metrics for learned and rules."""
    auto_all = np.load(ds.DATA / "r1" / "automation.npy", mmap_mode="r")
    ana = _ana_cache()
    loader = torch.utils.data.DataLoader(dset, batch_size=len(dset), shuffle=False, num_workers=0,
                                         collate_fn=ds.collate_coupler)
    b = next(iter(loader))
    bd = t05.to_device(b, dev)
    with torch.autocast("cuda", dtype=torch.float16):
        out = model(bd)
    out = {k: v.float().cpu() for k, v in out.items()}
    tg = b["targets"]
    N = len(b["ids"])
    items = dset.items
    lrn, rul = defaultdict(list), defaultdict(list)
    from omnimix.data.r1 import TEMPLATE_LENGTHS, make_automation
    oracle_l1, true_db = [], []
    for n, it in enumerate(items):
        nbt = int(it["n_beats"])
        d = int(np.random.default_rng(10_000 + n).integers(-dset.jitter, dset.jitter + 1)) if dset.jitter > 0 else 0
        a_out = it["a_center_beat"] - it["impact_pos"] * nbt     # transition start on deck A (beats)
        A = ana(it["a_id"])
        dbs = np.nonzero(A["beat_in_bar"] == 0)[0].astype(np.float64)

        def downbeat_dist(idx, n=nbt):   # core.impact_alignment_error on deck A's beat axis (unit: beats)
            return impact_alignment_error([a_out + idx / (P - 1) * n], dbs)
        true_idx = int(it["impact_idx"])
        true_db.append(downbeat_dist(true_idx))
        auto_t = np.asarray(auto_all[it["r1_row"]], np.float32)
        # learned
        li = int(out["impact_logits"][n, 0].argmax())
        ln = 4 * int(MIX_LENGTHS_BARS[int(out["length_logits"][n, 0].argmax())])   # each arm uses its own length
        lrn["technique"].append(int(out["technique_logits"][n, 0].argmax()) == it["technique"])
        lrn["length"].append(int(out["length_logits"][n, 0].argmax()) == it["length_idx"])
        lrn["vtrans"].append(int(out["vtrans_logits"][n, 0].argmax()) == it["vtrans"])
        lrn["auto_l1"].append(float((out["automation"][n, 0] - tg["automation"][n, 0]).abs().mean()))
        lrn["fx_l1"].append(float((out["fx_curves"][n, 0] - tg["fx"][n, 0]).abs().mean()))
        lrn["impact_err_beats"].append(abs(li * ln - true_idx * nbt) / (P - 1))
        lrn["impact_downbeat_beats"].append(downbeat_dist(li, ln))
        # rules (deck contexts = the same jittered windows the coupler sees)
        rel = np.arange(-8, 8)
        ma = store.music("a1", it["a_id"], it["a_center_beat"] + d + rel)
        mb = store.music("a1", it["b_id"], it["b_center_beat"] + d + rel)
        B_ = ana(it["b_id"])
        bwin = it["b_center_beat"] + d + rel
        b_drop = bool(np.isin(B_["drop_beats"], bwin).any())
        r = rule_transition(ma, mb, A["bpm"], B_["bpm"], A["key"], B_["key"], b_drop)
        rul["technique"].append(r["technique_idx"] == it["technique"])
        rul["length"].append(r["length_idx"] == it["length_idx"])
        rul["vtrans"].append(r["vtrans_idx"] == it["vtrans"])
        rul["auto_l1"].append(float(np.abs(r["automation"] - auto_t).mean()))
        rul["fx_l1"].append(float(np.abs(r["fx"] - np.asarray(tg["fx"][n, 0])).mean()))
        ri = r["impact_idx"]
        rn = 4 * int(r["length_bars"])
        rul["impact_err_beats"].append(abs(ri * rn - true_idx * nbt) / (P - 1))
        rul["impact_downbeat_beats"].append(downbeat_dist(ri, rn))
        rul["generated_bridge"].append(r["technique"] == "generated_bridge")
        # oracle-template reference: the R1 generator with the TRUE template and length, another seed
        ao, _ = make_automation(it["template"], int(MIX_LENGTHS_BARS[it["length_idx"]]), np.random.default_rng(1))
        oracle_l1.append(float(np.abs(ao - auto_t).mean()))
    za, zv = out["z_audio"][:, 0], out["z_video"][:, 0]
    ret = retrieval(za, zv)
    res = {"learned": {k: float(np.mean(v)) for k, v in lrn.items()}, "rules": {k: float(np.mean(v)) for k, v in rul.items()}}
    res["learned"].update(ret)
    res["rules"].update({"ret_a2v_top1": 1 / N, "ret_a2v_top5": min(1, 5 / N), "ret_v2a_top1": 1 / N,
                         "ret_v2a_top5": min(1, 5 / N)})
    res["learned"]["impact_within_1beat"] = float(np.mean(np.array(lrn["impact_err_beats"]) < 1.0))
    res["rules"]["impact_within_1beat"] = float(np.mean(np.array(rul["impact_err_beats"]) < 1.0))
    res["n"] = N
    res["oracle_template_auto_l1"] = float(np.mean(oracle_l1))
    res["true_impact_downbeat_beats"] = float(np.mean(true_db))
    return res


def retrieval(za: torch.Tensor, zv: torch.Tensor) -> dict:
    sim = za @ zv.t()
    N = sim.shape[0]
    y = torch.arange(N)
    r_a2v = (sim > sim[y, y][:, None]).sum(1)
    r_v2a = (sim.t() > sim[y, y][:, None]).sum(1)
    return {"ret_a2v_top1": float((r_a2v < 1).float().mean()), "ret_a2v_top5": float((r_a2v < 5).float().mean()),
            "ret_v2a_top1": float((r_v2a < 1).float().mean()), "ret_v2a_top5": float((r_v2a < 5).float().mean())}


@torch.no_grad()
def eval_coupler_real(model, dev, store, bank, max_groups):
    real = ds.CouplerDataset("real", "val", store=store, bank=bank)
    groups = t05.real_groups(real, max_groups or None, 0)
    loader = torch.utils.data.DataLoader(real, batch_sampler=t05.GroupBatchSampler(groups, 128, False),
                                         num_workers=4, collate_fn=ds.collate_coupler)
    ranks, sizes, zas, zvs, vt_ok, vt_rule_ok, p_first, ties = [], [], [], [], [], [], [], []
    for b in loader:
        b["frames_valid"] = torch.zeros_like(b["frames_valid"])
        bd = t05.to_device(b, dev)
        with torch.autocast("cuda", dtype=torch.float16):
            out = model(bd)
        lab = b["targets"]["label"][:, 0]
        za, zv = out["z_audio"][:, 0].float().cpu(), out["z_video"][:, 0].float().cpu()
        for hi, tie, s in t05.group_sync_scores(za, zv, lab):
            ranks.append(hi + 0.5 * tie)          # expected rank under random tie-breaking
            p_first.append((hi == 0) / (1 + tie))
            ties.append(tie > 0)
            sizes.append(s)
        pos = lab == 1
        zas.append(za[pos])
        zvs.append(zv[pos])
        vt = b["targets"]["vtrans"][:, 0][pos]
        vt_ok += (out["vtrans_logits"][:, 0].float().cpu()[pos].argmax(-1) == vt).tolist()
        vt_rule_ok += (vt == VT["hard_cut"]).tolist()   # rules on a plain beat cut: hard cut
    za, zv = torch.cat(zas), torch.cat(zvs)
    ret = retrieval(za, zv)
    ranks, sizes = np.array(ranks), np.array(sizes)
    N = len(za)
    return {"n_groups": int(len(ranks)), "mean_group_size": float(sizes.mean()),
            "share_groups_with_ties": float(np.mean(ties)),
            "learned": {"sync_top1": float(np.mean(p_first)), "sync_mean_rank": float(ranks.mean()),
                        "vtrans_acc": float(np.mean(vt_ok)), **ret},
            "rules": {"sync_top1": float(np.mean(1.0 / sizes)), "sync_mean_rank": float(np.mean((sizes - 1) / 2)),
                      "vtrans_acc": float(np.mean(vt_rule_ok)), "ret_a2v_top1": 1 / N, "ret_a2v_top5": 5 / N,
                      "ret_v2a_top1": 1 / N, "ret_v2a_top5": 5 / N}}


def plot_curves(fig_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), dpi=160)
    for ax, run, keys in ((axes[0], "runs/planner", ("val_r5", "val_r4", "val_r1")),
                          (axes[1], "runs/coupler", ("val_synth", "val_real"))):
        p = Path(run) / "log.jsonl"
        if not p.exists():
            continue
        rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
        tr = [r for r in rows if r["type"] == "train"]
        ev = [r for r in rows if r["type"] == "eval"]
        if tr:
            s, l = np.array([r["step"] for r in tr]), np.array([r["loss"] for r in tr])
            k = min(10, len(l))
            ax.plot(s[k - 1:], np.convolve(l, np.ones(k) / k, "valid"), color="#9aa5b1", lw=1, label="train (moving avg)")
        cols = ("#1f5aa6", "#d1495b", "#2e8b57")
        for c, key in zip(cols, keys):
            ax.plot([r["step"] for r in ev], [r[key] for r in ev], color=c, lw=1.6, label=key.replace("_", " "))
        best = [r for r in ev if r.get("improved")]
        if best:
            ax.axvline(best[-1]["step"], color="#555", ls="--", lw=1, label=f"best (step {best[-1]['step']})")
        stop = [r for r in rows if r["type"] == "stop"]
        ax.set_title(f"{Path(run).name}" + (f" - stop: {stop[-1]['reason']}" if stop else ""))
        ax.set_xlabel("step")
        ax.set_ylabel("loss")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path)


def main() -> None:
    args = parse()
    t0 = time.time()
    torch.set_num_threads(4)
    snap = t05.use_snapshot()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    store, bank = ds.AnalysisStore(), ds.ShotBank(ds.DATA / "r5")
    grammar = CutGrammar(ds.DATA / "r4" / "cut_grammar.parquet")
    planner = t05.load_planner(Path(args.planner), str(dev))
    coupler = t05.load_coupler(Path(args.coupler), str(dev))
    metrics = {"snapshot": snap}
    va = t05.planner_sets("val", store, bank)
    # R5 val split into real / synthetic episodes
    for kind in ("real", "synthetic"):
        sub = torch.utils.data.Subset(va["r5"], [i for i, it in enumerate(va["r5"].items) if it["kind"] == kind])
        ld = torch.utils.data.DataLoader(sub, batch_size=args.batch, shuffle=False, num_workers=4,
                                         collate_fn=ds.collate_planner)
        metrics[f"planner_r5_{kind}"] = eval_planner(planner, ld, store, grammar, dev)
        metrics[f"planner_r5_{kind}"]["n_episodes"] = len(sub)
    ld = torch.utils.data.DataLoader(va["r4"], batch_size=args.batch, shuffle=False, num_workers=4,
                                     collate_fn=ds.collate_planner)
    metrics["planner_r4"] = eval_planner(planner, ld, store, grammar, dev)
    metrics["planner_r4"]["n_windows"] = len(va["r4"])
    for jit in (args.jitter, 0):
        dset = t05.JitterCouplerDataset("synth", "val", store=store, bank=bank, jitter=jit, fixed=True)
        metrics[f"coupler_synth_jitter{jit}"] = eval_coupler_synth(coupler, dset, dev, store)
    metrics["coupler_real"] = eval_coupler_real(coupler, dev, store, bank, args.max_real_groups)
    metrics["time_s"] = time.time() - t0

    # ---- table
    rows = []
    exp = {"cut_beat_hit_70ms": ">= 0.95", "impact_downbeat_beats": "< 1 beat (synthetic held-out; SPEC 7)",
           "impact_err_beats": "(stricter, not pre-registered)"}

    def add(metric, dataset, block, key, n, lower_better=False, note=""):
        lv, rv = block["learned"].get(key, float("nan")), block["rules"].get(key, float("nan"))
        e = exp.get(key, "")
        met = ""
        if key == "cut_beat_hit_70ms":
            met = str(lv >= 0.95)
        if key in ("impact_err_beats", "impact_downbeat_beats") and "synth" in dataset:
            met = str(lv < 1.0)
        better = "" if (math.isnan(lv) or math.isnan(rv)) else ("learned" if ((lv < rv) if lower_better else (lv > rv))
                                                                 else ("tie" if lv == rv else "rules"))
        rows.append({"metric": metric, "dataset": dataset, "n": n, "learned": round(lv, 4), "rules": round(rv, 4),
                     "better": better, "expectation": e, "expectation_met_learned": met, "note": note})

    for ds_name in ("planner_r5_real", "planner_r5_synthetic", "planner_r4"):
        m = metrics[ds_name]
        nshot = m["learned"]["n_shot_beats"]
        ncut = m["learned"]["n_cuts_target"]
        tag = ds_name.replace("planner_", "") + "_val"
        add("cut beat-hit rate (+-70 ms)", tag, m, "cut_beat_hit_70ms", m["learned"]["n_cuts_pred"],
            note="decoded cuts vs analysis beat grid; on-beat by construction")
        add("cut F1 (+-1 beat) vs target cuts", tag, m, "cut_f1_1beat", ncut)
        add("shot-choice accuracy (top-1)", tag, m, "shot_top1", nshot,
            note=f"teacher-forced per beat; chance {m['learned']['chance_shot_top1']:.4f}")
        add("shot-choice top-3", tag, m, "shot_top3", nshot)
        add("decoded shot accuracy", tag, m, "shot_decoded_acc", nshot, note="decoded EDL vs target shot per beat")
        add("video transition accuracy at cuts", tag, m, "vtrans_acc_at_cuts", ncut,
            note=f"hard_cut share {m['learned']['majority_vtrans_share']:.3f}")
    for jit in (args.jitter, 0):
        m = metrics[f"coupler_synth_jitter{jit}"]
        tag = f"r7_synth_val_jitter{jit}"
        n = m["n"]
        add("technique accuracy (DJ)", tag, m, "technique", n)
        add("length accuracy (bars)", tag, m, "length", n)
        add("video transition accuracy", tag, m, "vtrans", n)
        add("automation L1", tag, m, "auto_l1", n, True,
            note=f"oracle-template R1 redraw {m['oracle_template_auto_l1']:.4f}")
        add("FX curve L1", tag, m, "fx_l1", n, True)
        add("impact error (beats) vs true impact", tag, m, "impact_err_beats", n, True)
        add("impact within 1 beat (share)", tag, m, "impact_within_1beat", n)
        add("impact alignment error: impact -> nearest downbeat (beats)", tag, m, "impact_downbeat_beats", n, True,
            note=f"core.impact_alignment_error on deck A's beat grid; true R1 impact: {m['true_impact_downbeat_beats']:.3f}")
        for k in ("ret_a2v_top1", "ret_a2v_top5", "ret_v2a_top1", "ret_v2a_top5"):
            add(f"retrieval {k[4:7]} {k[-4:]}", tag, m, k, n, note="rules = chance (no embedding)")
    m = metrics["coupler_real"]
    tag = "r7_real_val"
    add("sync accuracy (true offset ranked 1st in its group)", tag, m, "sync_top1", m["n_groups"],
        note=f"group = positive + shifted/swapped negatives, mean size {m['mean_group_size']:.2f}; ties broken at random "
             f"(groups with ties {m['share_groups_with_ties']:.3f}); rules = chance")
    add("video transition accuracy (real cuts)", tag, m, "vtrans_acc", m["n_groups"], note="rules = always hard_cut")
    for k in ("ret_a2v_top1", "ret_a2v_top5", "ret_v2a_top1", "ret_v2a_top5"):
        add(f"retrieval {k[4:7]} {k[-4:]}", tag, m, k, m["n_groups"], note="among all val cuts; rules = chance")

    Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
    with open(args.csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    exp_dir = Path(args.exp)
    exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "metrics.json").write_text(json.dumps(metrics, indent=1, default=float))
    (exp_dir / "config.json").write_text(json.dumps(vars(args), indent=1))
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    ck = {k: {kk: (v.get(kk) if kk != "val" else None) for kk in ("step",)} for k, v in
          (("planner", torch.load(args.planner, map_location="cpu", weights_only=False)),
           ("coupler", torch.load(args.coupler, map_location="cpu", weights_only=False)))}
    (exp_dir / "provenance.json").write_text(json.dumps({"script": "scripts/eval_planner_coupler.py", "git_head": git,
                                                         "checkpoints": {"planner": args.planner, "coupler": args.coupler},
                                                         "checkpoint_steps": ck, "snapshot": snap,
                                                         "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, indent=1))
    plot_curves(Path(args.fig))
    print(json.dumps(rows[:3], indent=0)[:400])
    print(f"wrote {args.csv} ({len(rows)} rows) in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    sys.exit(main())
