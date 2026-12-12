"""L2 training samples: 33-frame bridge clips + coupler event items + beat-local MERT tokens (task T08).

Index and music tokens come from ``scripts/l2/build_l2_index.py`` (``data/l2/index.csv``, ``music_tokens.npz``).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch

import omnimix.data.datasets as ds
from omnimix import t05

PROJ = Path(__file__).resolve().parents[3]
L2_DATA = PROJ / "data" / "l2"


def read_clip(path: str, n: int = 33) -> np.ndarray:
    """(n, H, W, 3) uint8 RGB frames of an mp4 (OpenCV); repeats the last frame if the clip is short."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    fr = []
    while len(fr) < n:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    if not fr:
        raise RuntimeError(f"no frames: {path}")
    while len(fr) < n:
        fr.append(fr[-1])
    return np.stack(fr)


def event_item(store: ds.AnalysisStore, bank: ds.ShotBank, r: Any, half: int = 16) -> dict:
    """Coupler event item (``collate_coupler``) for one index row.

    E sources (R6 windows, R7 real cuts): ``t05.cut_event_item`` on the edit soundtrack. Synthetic R7 events:
    the same layout with side 0 beats from track A (before the centre) and side 1 from track B (after), times
    continuous across the junction.
    """
    sa = "" if pd.isna(r.shot_a) else str(r.shot_a)
    sb = "" if pd.isna(r.shot_b) else str(r.shot_b)
    if r.side0_set == "e" and r.side1_set == "e":
        return t05.cut_event_item(store, bank, r.side0_item, int(r.side0_beat), sa, sb, r.sample_id, half)
    rel = np.arange(-half, half)
    ba = store.get(r.side0_set, r.side0_item)["beats"]
    bb = store.get(r.side1_set, r.side1_item)["beats"]
    ca, cb = int(r.side0_beat), int(r.side1_beat)
    t_ref_a = float(ba[max(ca - half, 0)]) if len(ba) else 0.0
    shift = (float(ba[min(ca, len(ba) - 1)]) - t_ref_a) if len(ba) else 0.0
    ma = store.music(r.side0_set, r.side0_item, ca + rel[rel < 0], t_ref=t_ref_a)
    mb = store.music(r.side1_set, r.side1_item, cb + rel[rel >= 0],
                     t_ref=(float(bb[min(cb, len(bb) - 1)]) - shift) if len(bb) else 0.0)
    audio = {k: np.concatenate([ma[k], mb[k]], 0) for k in ma}
    it = _blank_item(bank, sa, sb, r.sample_id, half)
    it["audio"] = audio
    return it


def _blank_item(bank: ds.ShotBank, sa: str, sb: str, eid: str, half: int) -> dict:
    """``cut_event_item`` layout without an E soundtrack (audio filled in by the caller)."""
    from omnimix.core import EVENT_KINDS, FX_CONTROLS, MIX_CONTROLS, STEMS
    rel = np.arange(-half, half)
    rows = np.array([int(bank.by_shot.get(sa, -1)), int(bank.by_shot.get(sb, -1))])
    P = 64
    return {"audio": None, "audio_side": (rel >= 0).astype(np.int64), "audio_rel_beat": rel.astype(np.float32),
            "shots": bank.shots(rows), "frames": np.zeros((4, 1152), np.float32), "frames_valid": np.zeros(4, bool),
            "frames_rel": np.array([-0.6, -0.2, 0.2, 0.6], np.float32), "frames_side": np.array([0, 0, 1, 1]),
            "kind": EVENT_KINDS.index("video_cut"),
            "targets": {"technique": 0, "length": 0, "vtrans": 0, "label": 1,
                        "automation": np.zeros((2, len(STEMS), len(MIX_CONTROLS), P), np.float32),
                        "automation_mask": False, "fx": np.zeros((len(FX_CONTROLS), P), np.float32),
                        "fx_mask": False, "impact": np.zeros(P, np.float32)}, "id": eid}


class L2Dataset(torch.utils.data.Dataset):
    """Rows of ``index.csv`` of one split -> dict(pixels uint8 (F,H,W,3), caption, event, music*, sample_id)."""

    def __init__(self, split: str, index: Path = L2_DATA / "index.csv", music: Path = L2_DATA / "music_tokens.npz",
                 sources: str = ""):
        idx = pd.read_csv(index)
        mt = np.load(music)
        keep = (idx.split == split).to_numpy()
        if sources:
            keep &= idx.source.isin(sources.split(",")).to_numpy()
        self.rows = idx[keep].reset_index(drop=True)
        self.tok, self.time, self.valid = mt["tokens"][keep], mt["time"][keep], mt["valid"][keep]
        self.store = ds.AnalysisStore()
        self.bank = ds.ShotBank(ds.DATA / "r5")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> Dict[str, Any]:
        r = self.rows.iloc[i]
        return {"pixels": torch.from_numpy(read_clip(r.clip_path)), "caption": r.caption,
                "event": event_item(self.store, self.bank, r), "sample_id": r.sample_id, "source": r.source,
                "music": torch.from_numpy(self.tok[i].astype(np.float32)),
                "music_time": torch.from_numpy(self.time[i].astype(np.float32)),
                "music_valid": torch.from_numpy(self.valid[i].astype(bool))}


def collate(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Batch of L2 samples (batch 1 per GPU in practice)."""
    return {"pixels": torch.stack([b["pixels"] for b in batch]), "caption": [b["caption"] for b in batch],
            "event": ds.collate_coupler([b["event"] for b in batch]), "sample_id": [b["sample_id"] for b in batch],
            "source": [b["source"] for b in batch], "music": torch.stack([b["music"] for b in batch]),
            "music_time": torch.stack([b["music_time"] for b in batch]),
            "music_valid": torch.stack([b["music_valid"] for b in batch])}
