"""T05 helpers shared by ``scripts/train_planner.py``, ``scripts/train_coupler.py``,
``scripts/eval_planner_coupler.py`` and ``omnimix.plan``.

* data snapshot: the T04 stage keeps rewriting ``data/r{1,4,5,7}`` while T05 trains, so T05 reads a
  copy in ``data/t05_snapshot`` (``use_snapshot`` points ``omnimix.data.datasets.DATA`` there; the
  per-beat analysis store ``data/analysis`` is append-only and read live);
* loaders for the planner (R5 / R4 / R1) and the coupler (R7 synthetic events, R7 real cut groups
  = positive + its +-1-4-beat shifted and cross-edit swapped negatives);
* model wrappers (``CouplerModel`` = ``CouplerFrontEnd`` + ``TransitionCoupler``), checkpoint I/O,
  the hard-negative sync loss and the LR schedule.

Units: time in s, rel positions in beats, losses dimensionless, memory in GiB.
"""
from __future__ import annotations

import json
import math
import random
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Iterator, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

import omnimix.data.datasets as ds
from omnimix.core import EditMixPlanner, OmniMixConfig, TransitionCoupler

ROOT = ds.ROOT
SNAP = ROOT / "data" / "t05_snapshot"


def use_snapshot(snap: Path = SNAP) -> dict:
    """Point the T04 loaders at the T05 snapshot; returns the snapshot record (sizes, time taken)."""
    ds.DATA = Path(snap)
    return json.loads((Path(snap) / "snapshot.json").read_text())


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def to_device(x, dev: torch.device):
    """Recursively move tensors to ``dev`` (dtypes unchanged; fp16 comes from autocast)."""
    if torch.is_tensor(x):
        return x.to(dev, non_blocking=True)
    if isinstance(x, dict):
        return {k: to_device(v, dev) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(to_device(v, dev) for v in x)
    return x


def forever(loader) -> Iterator:
    """Endless iterator over a DataLoader (reshuffles each pass)."""
    while True:
        for b in loader:
            yield b


def lr_factor(step: int, warmup: int, total: int, floor: float = 0.05) -> float:
    """Linear warm-up then cosine decay to ``floor`` x base LR at ``total`` steps."""
    if step < warmup:
        return (step + 1) / warmup
    p = min(1.0, (step - warmup) / max(1, total - warmup))
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * p))


# ----------------------------------------------------------------------------- planner data
def planner_sets(split: str, store: Optional[ds.AnalysisStore] = None,
                 bank: Optional[ds.ShotBank] = None, max_beats: int = 256) -> Dict[str, ds.PlannerDataset]:
    """R5 episodes, R4 edit sequences and R1 transitions of one split (manifest split = by edit / track)."""
    store = store or ds.AnalysisStore()
    bank = bank or ds.ShotBank(ds.DATA / "r5")
    return {src: ds.PlannerDataset(src, split, max_beats=max_beats, store=store, bank=bank)
            for src in ("r5", "r4", "r1")}


def planner_loader(dset, batch: int, shuffle: bool, workers: int, seed: int = 0):
    g = torch.Generator()
    g.manual_seed(seed)
    return torch.utils.data.DataLoader(dset, batch_size=batch, shuffle=shuffle, num_workers=workers,
                                       collate_fn=ds.collate_planner, drop_last=False, generator=g,
                                       persistent_workers=workers > 0, pin_memory=True)


# ----------------------------------------------------------------------------- coupler data
class GroupBatchSampler(torch.utils.data.Sampler):
    """Batches of whole R7-real cut groups (positive + its shift / swap negatives)."""

    def __init__(self, groups: List[List[int]], groups_per_batch: int, shuffle: bool, seed: int = 0):
        self.groups, self.g, self.shuffle = groups, groups_per_batch, shuffle
        self.rng = random.Random(seed)

    def __iter__(self):
        order = list(range(len(self.groups)))
        if self.shuffle:
            self.rng.shuffle(order)
        for i in range(0, len(order), self.g):
            yield [j for k in order[i:i + self.g] for j in self.groups[k]]

    def __len__(self) -> int:
        return math.ceil(len(self.groups) / self.g)


def real_groups(dset: ds.CouplerDataset, max_groups: Optional[int] = None, seed: int = 0) -> List[List[int]]:
    """Index groups of ``CouplerDataset('real')``: one group per music-aligned cut, positive first."""
    df = pd.DataFrame(dset.items)[["video_id", "cut_idx", "label"]]
    df["i"] = np.arange(len(df))
    groups = [g.sort_values("label", ascending=False)["i"].tolist()
              for _, g in df.groupby(["video_id", "cut_idx"], sort=True)]
    groups = [g for g in groups if dset.items[g[0]]["label"] == 1]
    if max_groups is not None and len(groups) > max_groups:
        groups = random.Random(seed).sample(groups, max_groups)
    return groups


def coupler_loaders(split: str, synth_batch: int, real_groups_per_batch: int, workers: int, shuffle: bool,
                    store=None, bank=None, max_real_groups: Optional[int] = None, seed: int = 0,
                    jitter: int = 0, fixed_jitter: bool = False):
    """(synth DataLoader, real DataLoader, sizes) for one split."""
    store = store or ds.AnalysisStore()
    bank = bank or ds.ShotBank(ds.DATA / "r5")
    syn = JitterCouplerDataset("synth", split, store=store, bank=bank, jitter=jitter, fixed=fixed_jitter)
    real = ds.CouplerDataset("real", split, store=store, bank=bank)
    groups = real_groups(real, max_real_groups, seed)
    g = torch.Generator()
    g.manual_seed(seed)
    ls = torch.utils.data.DataLoader(syn, batch_size=synth_batch, shuffle=shuffle, num_workers=workers,
                                     collate_fn=ds.collate_coupler, generator=g, pin_memory=True,
                                     persistent_workers=workers > 0)
    lr = torch.utils.data.DataLoader(real, batch_sampler=GroupBatchSampler(groups, real_groups_per_batch, shuffle, seed),
                                     num_workers=workers, collate_fn=ds.collate_coupler, pin_memory=True,
                                     persistent_workers=workers > 0)
    sizes = {"synth_events": len(syn), "real_pairs": sum(len(g) for g in groups), "real_groups": len(groups),
             "real_frames_ok_pairs": int(sum(bool(real.items[j]["frames_ok"]) for g in groups for j in g))}
    return ls, lr, sizes


class CouplerModel(nn.Module):
    """``CouplerFrontEnd`` (music / shot tokenizers + frame projection) followed by ``TransitionCoupler``."""

    def __init__(self, cfg: OmniMixConfig):
        super().__init__()
        self.cfg = cfg
        self.fe = ds.CouplerFrontEnd(cfg)
        self.coupler = TransitionCoupler(cfg)

    def forward(self, b: dict) -> Dict[str, torch.Tensor]:
        return self.coupler(self.fe(b))


def hard_negative_nce(z_a: torch.Tensor, z_v: torch.Tensor, label: torch.Tensor, tau: float = 0.07,
                      within_group: bool = True) -> torch.Tensor:
    """Video -> audio sync InfoNCE: each cut's true audio window against its own negatives (audio shifted by
    +-1-4 beats, audio swapped from another edit) when ``within_group``, else against every audio window of the
    batch. Batches come from ``GroupBatchSampler`` (groups contiguous, positive first), so the group id is
    cumsum(label) - 1. z_a, z_v (N, D) L2-normalised, label (N,) {0,1}."""
    pos = torch.nonzero(label == 1).squeeze(-1)
    if pos.numel() < 1 or z_a.shape[0] < 2:
        return z_a.sum() * 0.0
    logits = z_v[pos].float() @ z_a.float().t() / tau
    if within_group:
        gid = torch.cumsum((label == 1).long(), 0) - 1
        logits = logits.masked_fill(gid[None, :] != gid[pos][:, None], float("-inf"))
    return F.cross_entropy(logits, pos)


def group_sync_scores(z_a: torch.Tensor, z_v: torch.Tensor, label: torch.Tensor, eps: float = 1e-6) -> list:
    """Per cut group: (n candidates scoring strictly higher than the true audio, n tied within ``eps``, group size),
    scored by cosine to the positive's z_v. P(true audio ranked first) under random tie-breaking =
    [n_higher == 0] / (1 + n_tied). Same batch layout as ``hard_negative_nce``."""
    gid = torch.cumsum((label == 1).long(), 0) - 1
    pos = torch.nonzero(label == 1).squeeze(-1)
    res = []
    for g, p in enumerate(pos.tolist()):
        members = torch.nonzero(gid == g).squeeze(-1)
        others = members[members != p]
        sims = z_a[others].float() @ z_v[p].float()
        sp = float(z_a[p].float() @ z_v[p].float())
        res.append((int((sims > sp + eps).sum()), int(((sims - sp).abs() <= eps).sum()), int(members.numel())))
    return res


class JitterCouplerDataset(ds.CouplerDataset):
    """``CouplerDataset('synth')`` whose deck-A/B context windows are shifted together by d beats
    (|d| <= ``jitter``): T04 centres both windows on the true impact, which the coupler could otherwise read
    off the window centre; at inference the impact is unknown. ``fixed=True`` -> a deterministic shift per item
    (held-out evaluation); otherwise random per draw."""

    def __init__(self, *a, jitter: int = 0, fixed: bool = False, **k):
        super().__init__(*a, **k)
        self.jitter, self.fixed = int(jitter), fixed

    def __getitem__(self, i: int) -> dict:
        if self.source != "synth" or self.jitter <= 0:
            return super().__getitem__(i)
        if self.fixed:
            d = int(np.random.default_rng(10_000 + i).integers(-self.jitter, self.jitter + 1))
        else:  # numpy global RNG: torch seeds it per DataLoader worker
            d = int(np.random.randint(-self.jitter, self.jitter + 1))
        it = self.items[i]
        a0, b0 = it["a_center_beat"], it["b_center_beat"]
        it["a_center_beat"], it["b_center_beat"] = a0 + d, b0 + d
        try:
            out = super().__getitem__(i)
        finally:
            it["a_center_beat"], it["b_center_beat"] = a0, b0
        out["jitter"] = d
        return out


def cut_event_item(store: ds.AnalysisStore, bank: ds.ShotBank, video_id: str, centre_beat: int, shot_a: str,
                   shot_b: str, event_id: str = "event", half: int = 16) -> dict:
    """One coupler event (``collate_coupler`` item) for a video cut / bridge window of an E edit, built exactly like
    an R7 real pair: soundtrack beats ``centre_beat + [-half, half)`` (side 0 before, 1 after), the outgoing /
    incoming shot from the R5 bank by shot id (missing -> invalid), boundary frames masked, kind ``video_cut``."""
    from omnimix.core import EVENT_KINDS, FX_CONTROLS, MIX_CONTROLS, STEMS
    rel = np.arange(-half, half)
    rows = np.array([int(bank.by_shot.get(shot_a, -1)), int(bank.by_shot.get(shot_b, -1))])
    P = 64
    return {"audio": store.music("e", video_id, centre_beat + rel), "audio_side": (rel >= 0).astype(np.int64),
            "audio_rel_beat": rel.astype(np.float32), "shots": bank.shots(rows),
            "frames": np.zeros((4, 1152), np.float32), "frames_valid": np.zeros(4, bool),
            "frames_rel": np.array([-0.6, -0.2, 0.2, 0.6], np.float32), "frames_side": np.array([0, 0, 1, 1]),
            "kind": EVENT_KINDS.index("video_cut"),
            "targets": {"technique": 0, "length": 0, "vtrans": 0, "label": 1,
                        "automation": np.zeros((2, len(STEMS), len(MIX_CONTROLS), P), np.float32),
                        "automation_mask": False, "fx": np.zeros((len(FX_CONTROLS), P), np.float32),
                        "fx_mask": False, "impact": np.zeros(P, np.float32)}, "id": event_id}


# ----------------------------------------------------------------------------- checkpoints
def save_ckpt(path: Path, model: nn.Module, cfg: OmniMixConfig, **meta) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "cfg": asdict(cfg), **meta}, tmp)
    tmp.replace(path)


def load_planner(path: Path, device: str = "cpu") -> EditMixPlanner:
    ck = torch.load(path, map_location=device, weights_only=False)
    m = EditMixPlanner(OmniMixConfig(**ck["cfg"]))
    m.load_state_dict(ck["model"])
    return m.to(device).eval()


def load_coupler(path: Path, device: str = "cpu") -> CouplerModel:
    ck = torch.load(path, map_location=device, weights_only=False)
    m = CouplerModel(OmniMixConfig(**ck["cfg"]))
    m.load_state_dict(ck["model"])
    return m.to(device).eval()


class JsonlLog:
    """Append-only JSONL logger (one dict per line, flushed)."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(path, "a")

    def __call__(self, **row) -> None:
        self.f.write(json.dumps(row, default=float) + "\n")
        self.f.flush()


__all__ = ["ROOT", "SNAP", "use_snapshot", "seed_all", "to_device", "forever", "lr_factor", "planner_sets",
           "planner_loader", "GroupBatchSampler", "real_groups", "coupler_loaders", "CouplerModel",
           "hard_negative_nce", "group_sync_scores", "JitterCouplerDataset", "cut_event_item", "save_ckpt", "load_planner", "load_coupler", "JsonlLog"]
