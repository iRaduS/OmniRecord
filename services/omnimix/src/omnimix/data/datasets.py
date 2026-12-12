"""PyTorch datasets + collate functions that emit exactly the tensors ``core.py`` consumes.

Planner (``EditMixPlanner`` + ``planner_loss``):
  PlannerDataset("r5" | "r4" | "r1") -> collate_planner -> {"music", "shots", "targets", "beat_valid", ...}
    music:  MusicTokenizer keys (feat, section, key, beat_in_bar, bar_in_phrase, log_bpm, energy,
            time_sec, track_id, src_time_sec, valid)
    shots:  ShotTokenizer keys (feat, shot_type, source_type, quality, motion, artist_visible,
            anchored, track_id, t_start, t_end, valid)
    targets: r5/r4 -> cut, shot, vtrans;  r1 -> cue (pool mode: cue-out on A, cue-in on B)
Coupler (``TransitionCoupler`` + ``coupler_loss``):
  CouplerDataset("synth" | "real") -> collate_coupler -> {"audio", "video", "kind", "targets", "valid", ...}
  with E = 1 event per sample (B, 1, ...); ``CouplerFrontEnd`` turns the raw per-beat / per-shot / per-frame
  fields into the ``ev`` dict (audio_ctx, video_ctx in d_model) the coupler takes.
ACE-Step LoRA: R3Dataset -> collate_r3 (stereo audio, repaint range, caption, bpm, keyscale).

Feature units: time in s, rel_beat in beats, log_bpm = log(bpm / 120), MERT/SigLIP features as stored.
"""
from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from omnimix.core import (EVENT_KINDS, IGNORE, MIX_CONTROLS, STEMS, FX_CONTROLS, MusicTokenizer,
                          OmniMixConfig, ShotTokenizer)

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data"
MUSIC_KEYS = ("feat", "section", "key", "beat_in_bar", "bar_in_phrase", "log_bpm", "energy", "time_sec",
              "track_id", "src_time_sec", "valid")
SHOT_KEYS = ("feat", "shot_type", "source_type", "quality", "motion", "artist_visible", "anchored", "track_id",
             "t_start", "t_end", "valid")
QUALITY_COLS = ("q_blur", "q_shake", "q_exposure", "q_noise", "q_aesthetic", "q_vqa")
P = 64


def track_int(item: str) -> int:
    """Stable 31-bit integer id of a music item (``track_id`` for availability masks)."""
    return int(hashlib.md5(item.encode()).hexdigest()[:8], 16) & 0x7FFFFFFF


class AnalysisStore:
    """LRU cache of analysis npz files -> per-beat MusicTokenizer fields."""

    KEYS = ("beats", "beat_in_bar", "bar_in_phrase", "section", "ibi", "energy", "mert", "key_idx")

    def __init__(self, root: Path = DATA / "analysis", max_items: int = 256):
        self.root, self.max = Path(root), max_items
        self.cache: "OrderedDict[tuple, dict]" = OrderedDict()

    def get(self, set_name: str, item: str) -> dict:
        k = (set_name, item)
        if k in self.cache:
            self.cache.move_to_end(k)
            return self.cache[k]
        z = np.load(self.root / set_name / f"{item}.npz", allow_pickle=False)
        d = {kk: z[kk] for kk in self.KEYS}
        self.cache[k] = d
        if len(self.cache) > self.max:
            self.cache.popitem(last=False)
        return d

    def music(self, set_name: str, item: str, idx: np.ndarray, t_ref: Optional[float] = None) -> Dict[str, np.ndarray]:
        """Fields for beat indices ``idx`` (out-of-range -> valid False). time_sec = beat time - t_ref."""
        d = self.get(set_name, item)
        nb = len(d["beats"])
        idx = np.asarray(idx, np.int64)
        ok = (idx >= 0) & (idx < nb)
        j = np.clip(idx, 0, max(nb - 1, 0))
        t = d["beats"][j].astype(np.float64)
        t_ref = float(t[ok][0]) if t_ref is None and ok.any() else (t_ref or 0.0)
        bpm = 60.0 / np.maximum(d["ibi"][j].astype(np.float64), 1e-3)
        return {
            "feat": np.where(ok[:, None], d["mert"][j].astype(np.float32), 0.0).astype(np.float32),
            "section": np.where(ok, d["section"][j], 7).astype(np.int64),
            "key": np.full(len(idx), int(d["key_idx"]), np.int64),
            "beat_in_bar": np.clip(d["beat_in_bar"][j], 0, 3).astype(np.int64),
            "bar_in_phrase": np.clip(d["bar_in_phrase"][j], 0, 7).astype(np.int64),
            "log_bpm": np.where(ok, np.log(np.clip(bpm, 30, 300) / 120.0), 0.0).astype(np.float32),
            "energy": np.where(ok[:, None], d["energy"][j], 0.0).astype(np.float32),
            "time_sec": np.where(ok, t - t_ref, 0.0).astype(np.float32),
            "track_id": np.full(len(idx), track_int(item), np.int64),
            "src_time_sec": np.where(ok, t, -1.0).astype(np.float32),
            "valid": ok,
        }


class ShotBank:
    """R5 shot bank (data/r5/bank.parquet + bank_feat.npy) -> ShotTokenizer fields."""

    def __init__(self, root: Path = DATA / "r5"):
        self.df = pd.read_parquet(Path(root) / "bank.parquet")
        self.feat = np.load(Path(root) / "bank_feat.npy", mmap_mode="r")
        self.by_shot = self.df[self.df.origin == "real"].drop_duplicates("shot_id").set_index("shot_id")["bank_idx"]
        cols = self.df.set_index("bank_idx").sort_index()
        self.shot_type = cols["shot_type"].to_numpy(np.int64)
        self.source_type = cols["source_type"].to_numpy(np.int64)
        self.quality = np.nan_to_num(cols[list(QUALITY_COLS)].to_numpy(np.float32))
        self.motion = np.nan_to_num(cols[["motion_mag", "motion_dir"]].to_numpy(np.float32))
        self.artist = np.nan_to_num(cols["artist_visible"].to_numpy(np.float32))

    def shots(self, rows: np.ndarray) -> Dict[str, np.ndarray]:
        rows = np.asarray(rows, np.int64)
        ok = rows >= 0
        j = np.where(ok, rows, 0)
        n = len(rows)
        return {
            "feat": np.where(ok[:, None], np.asarray(self.feat[j], np.float32), 0.0).astype(np.float32),
            "shot_type": self.shot_type[j], "source_type": self.source_type[j],
            "quality": self.quality[j], "motion": self.motion[j], "artist_visible": self.artist[j],
            "anchored": np.zeros(n, bool), "track_id": np.full(n, -1, np.int64),
            "t_start": np.zeros(n, np.float32), "t_end": np.zeros(n, np.float32), "valid": ok,
        }


# ----------------------------------------------------------------------------- planner
class PlannerDataset(torch.utils.data.Dataset):
    """Planner samples from R5 episodes, R4 edit sequences or R1 transitions (pool mode)."""

    def __init__(self, source: str, split: str = "train", max_beats: int = 256, store: Optional[AnalysisStore] = None,
                 bank: Optional[ShotBank] = None, r1_context_beats: int = 32):
        self.source, self.split, self.max_beats = source, split, max_beats
        self.store = store or AnalysisStore()
        self.items: List[dict] = []
        self.ctx = r1_context_beats
        if source == "r5":
            self.bank = bank or ShotBank()
            ep = pd.read_parquet(DATA / "r5" / "episodes.parquet")
            self.items = ep[ep.split == split].to_dict("records")
        elif source == "r4":
            self.bank = bank or ShotBank()
            for f in sorted((DATA / "r4" / "seq").glob("*.npz")):
                vid = f.stem
                from omnimix.data.music_utils import manifest_info
                if manifest_info("e", vid)[0] != split or not (DATA / "analysis" / "e" / f"{vid}.npz").exists():
                    continue
                n = len(np.load(f)["cut"])
                for b0 in range(0, max(1, n - max_beats // 4), max_beats * 3 // 4):
                    self.items.append({"video_id": vid, "path": str(f), "b0": b0, "b1": min(n, b0 + max_beats)})
        elif source == "r1":
            df = pd.read_parquet(DATA / "r1" / "transitions.parquet")
            self.items = df[df.split == split].to_dict("records")
        else:
            raise ValueError(source)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict:
        it = self.items[i]
        if self.source == "r5":
            p = Path(str(it.get("path") or DATA / "r5" / "episodes" / f"{it['eid']}.npz"))
            z = np.load(p if p.is_absolute() else ROOT / p)
            b0, b1 = int(it["b0"]), int(it["b1"])
            music = self.store.music(it["music_set"], it["music_item"], np.arange(b0, b1))
            shots = self.bank.shots(z["pool"])
            tg = {"cut": z["cut"].astype(np.float32), "shot": z["shot"].astype(np.int64),
                  "vtrans": z["vtrans"].astype(np.int64)}
        elif self.source == "r4":
            z = np.load(it["path"], allow_pickle=True)
            b0, b1 = it["b0"], it["b1"]
            music = self.store.music("e", it["video_id"], np.arange(b0, b1))
            rows = np.array([int(self.bank.by_shot.get(s, -1)) for s in z["shot_ids"]], np.int64)
            if len(rows) == 0:
                rows = np.array([-1])
            shots = self.bank.shots(rows)
            shot = z["shot"][b0:b1].astype(np.int64)
            bad = (shot >= 0) & (rows[np.clip(shot, 0, len(rows) - 1)] < 0)
            tg = {"cut": z["cut"][b0:b1].astype(np.float32), "shot": np.where(bad, IGNORE, shot),
                  "vtrans": z["vtrans"][b0:b1].astype(np.int64)}
        else:  # r1 pool mode: A context + window, then B window + context; cue targets
            nbt, c = int(it["n_beats"]), self.ctx
            ia = np.arange(it["a_out_beat"] - c, it["a_out_beat"] + nbt)
            ib = np.arange(it["b_in_beat"], it["b_in_beat"] + nbt + c)
            ma, mb = self.store.music("a1", it["a_id"], ia), self.store.music("a1", it["b_id"], ib)
            music = {k: np.concatenate([ma[k], mb[k]]) for k in MUSIC_KEYS}
            cue = np.zeros((len(ia) + len(ib), 2), np.float32)
            cue[c, 1] = 1.0              # cue-out on deck A (transition starts here)
            cue[len(ia), 0] = 1.0        # cue-in on deck B
            shots = _empty_shot()
            tg = {"cue": cue}
        return {"music": music, "shots": shots, "targets": tg, "id": str(it.get("eid", it.get("tid", it.get("video_id"))))}


def _empty_shot() -> Dict[str, np.ndarray]:
    return {"feat": np.zeros((1, 1152), np.float32), "shot_type": np.zeros(1, np.int64),
            "source_type": np.zeros(1, np.int64), "quality": np.zeros((1, 6), np.float32),
            "motion": np.zeros((1, 2), np.float32), "artist_visible": np.zeros(1, np.float32),
            "anchored": np.zeros(1, bool), "track_id": np.full(1, -1, np.int64), "t_start": np.zeros(1, np.float32),
            "t_end": np.zeros(1, np.float32), "valid": np.zeros(1, bool)}


def _pad_stack(arrs: List[np.ndarray], n: int, fill) -> torch.Tensor:
    out = np.full((len(arrs), n) + arrs[0].shape[1:], fill, dtype=arrs[0].dtype)
    for i, a in enumerate(arrs):
        out[i, :len(a)] = a
    return torch.from_numpy(out)


def collate_planner(batch: List[dict]) -> dict:
    nb = max(len(b["music"]["valid"]) for b in batch)
    ns = max(len(b["shots"]["valid"]) for b in batch)
    music = {k: _pad_stack([b["music"][k] for b in batch], nb, False if k == "valid" else 0) for k in MUSIC_KEYS}
    shots = {k: _pad_stack([b["shots"][k] for b in batch], ns, False if k == "valid" else 0) for k in SHOT_KEYS}
    keys = set.intersection(*[set(b["targets"]) for b in batch])
    fills = {"cut": 0.0, "shot": IGNORE, "vtrans": IGNORE, "cue": 0.0, "highlight": np.nan}
    tg = {k: _pad_stack([b["targets"][k] for b in batch], nb, fills[k]) for k in keys}
    return {"music": music, "shots": shots, "targets": tg, "beat_valid": music["valid"].clone(),
            "ids": [b["id"] for b in batch]}


# ----------------------------------------------------------------------------- coupler
class CouplerDataset(torch.utils.data.Dataset):
    """R7 events (one per sample). ``synth``: R1 + programmatic video transition; ``real``: E-edit cuts."""

    def __init__(self, source: str, split: str = "train", store: Optional[AnalysisStore] = None,
                 bank: Optional[ShotBank] = None, half: int = 8, positives_only: bool = False):
        self.source, self.half = source, half
        self.store, self.bank = store or AnalysisStore(), bank or ShotBank()
        r7 = DATA / "r7"
        df = pd.read_parquet(r7 / f"{source}.parquet")
        df = df[df.split == split]
        if source == "real" and positives_only:
            df = df[df.label == 1]
        self.items = df.to_dict("records")
        self.frames = np.load(r7 / f"{source}_frames.npy", mmap_mode="r")
        if source == "synth":
            self.fx = np.load(r7 / "synth_fx.npy", mmap_mode="r")
            self.auto = np.load(DATA / "r1" / "automation.npy", mmap_mode="r")
            self.frame_rel = np.array([-6, -2, 2, 6], np.float32)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict:
        it, h = self.items[i], self.half
        rel = np.arange(-h, h)
        if self.source == "synth":
            ma = self.store.music("a1", it["a_id"], it["a_center_beat"] + rel)
            mb = self.store.music("a1", it["b_id"], it["b_center_beat"] + rel)
            audio = {k: np.concatenate([ma[k], mb[k]]) for k in MUSIC_KEYS}
            a_side = np.r_[np.zeros(2 * h), np.ones(2 * h)].astype(np.int64)
            a_rel = np.r_[rel, rel].astype(np.float32)
            frel = self.frame_rel * it["n_beats"] / (P - 1)
            kind = EVENT_KINDS.index("audio_video_transition")
            tg = {"technique": it["technique"], "length": it["length_idx"], "vtrans": it["vtrans"],
                  "automation": np.asarray(self.auto[it["r1_row"]], np.float32), "automation_mask": True,
                  "fx": np.asarray(self.fx[_row(it, "fx_row", "frame_row")], np.float32), "fx_mask": True,
                  "impact": _onehot(it["impact_idx"]), "label": 1}
            frames, fok = np.asarray(self.frames[it["frame_row"]], np.float32), bool(it["frames_ok"])
        else:
            rel2 = np.arange(-2 * h, 2 * h)
            audio = self.store.music("e", it["audio_item"], it["center_beat"] + rel2)
            a_side = (rel2 >= 0).astype(np.int64)
            a_rel = rel2.astype(np.float32)
            frel = np.array([-0.3, -0.1, 0.1, 0.3], np.float32) / 0.5   # ~beats at 120 BPM
            kind = EVENT_KINDS.index("video_cut")
            pos = int(it["label"]) == 1
            tg = {"technique": IGNORE, "length": IGNORE, "vtrans": int(it["vtrans"]) if pos else IGNORE,
                  "automation": np.zeros((2, len(STEMS), len(MIX_CONTROLS), P), np.float32), "automation_mask": False,
                  "fx": np.zeros((len(FX_CONTROLS), P), np.float32), "fx_mask": False,
                  "impact": _onehot(it["impact_idx"]) if pos else np.zeros(P, np.float32), "label": int(it["label"])}
            fr = int(it["frame_row"])
            fok = bool(it["frames_ok"]) and fr >= 0
            frames = np.asarray(self.frames[fr], np.float32) if fok else np.zeros((4, 1152), np.float32)
        shots = self.bank.shots(np.array([it["shot_out"], it["shot_in"]]))
        return {"audio": audio, "audio_side": a_side, "audio_rel_beat": a_rel, "shots": shots,
                "frames": frames, "frames_valid": np.full(4, fok), "frames_rel": frel.astype(np.float32),
                "frames_side": np.array([0, 0, 1, 1]), "kind": kind, "targets": tg, "id": it["eid"]}


def _row(it: dict, key: str, fallback: str) -> int:
    """Integer row pointer ``it[key]``; rows written before ``key`` existed fall back to ``it[fallback]``."""
    v = it.get(key)
    if v is None or (isinstance(v, float) and np.isnan(v)):
        v = it[fallback]
    return int(v)


def _onehot(k: int) -> np.ndarray:
    y = np.zeros(P, np.float32)
    if 0 <= int(k) < P:
        y[int(k)] = 1.0
    return y


def collate_coupler(batch: List[dict]) -> dict:
    """E = 1 event per sample: every tensor gets shape (B, 1, ...)."""
    st = lambda xs: torch.from_numpy(np.stack(xs))[:, None]
    audio = {k: st([b["audio"][k] for b in batch]) for k in MUSIC_KEYS}
    shots = {k: st([b["shots"][k] for b in batch]) for k in SHOT_KEYS}
    tg = {}
    for k in ("technique", "length", "vtrans", "label"):
        tg[k] = torch.tensor([b["targets"][k] for b in batch], dtype=torch.long)[:, None]
    for k in ("automation", "fx", "impact"):
        tg[k] = st([b["targets"][k] for b in batch])
    for k in ("automation_mask", "fx_mask"):
        tg[k] = torch.tensor([b["targets"][k] for b in batch], dtype=torch.bool)[:, None]
    return {"audio": audio, "audio_side": st([b["audio_side"] for b in batch]),
            "audio_rel_beat": st([b["audio_rel_beat"] for b in batch]), "shots": shots,
            "frames": st([b["frames"] for b in batch]), "frames_valid": st([b["frames_valid"] for b in batch]),
            "frames_rel": st([b["frames_rel"] for b in batch]), "frames_side": st([b["frames_side"] for b in batch]),
            "kind": torch.tensor([b["kind"] for b in batch], dtype=torch.long)[:, None], "targets": tg,
            "valid": (tg["label"] == 1), "ids": [b["id"] for b in batch]}


class CouplerFrontEnd(nn.Module):
    """Raw coupler batch -> TransitionCoupler ``ev``: tokenises music (MusicTokenizer), the two shots
    (ShotTokenizer) and projects the 4 boundary-frame SigLIP features (Linear 1152 -> d).
    Pass a planner's tokenizers to share weights, or let it build its own."""

    def __init__(self, cfg: OmniMixConfig, music_tok: Optional[nn.Module] = None, shot_tok: Optional[nn.Module] = None):
        super().__init__()
        self.music_tok = music_tok or MusicTokenizer(cfg)
        self.shot_tok = shot_tok or ShotTokenizer(cfg)
        self.frame_proj = nn.Sequential(nn.LayerNorm(cfg.shot_feat_dim), nn.Linear(cfg.shot_feat_dim, cfg.d_model))

    def forward(self, b: dict) -> Dict[str, torch.Tensor]:
        B, E = b["kind"].shape
        fl = lambda d: {k: v.flatten(0, 1) for k, v in d.items()}
        a = self.music_tok(fl(b["audio"])).view(B, E, -1, self.music_tok.norm.normalized_shape[0])
        s = self.shot_tok(fl(b["shots"])).view(B, E, -1, a.shape[-1])
        f = self.frame_proj(b["frames"])
        Ws = s.shape[2]
        return {
            "audio_ctx": a, "audio_side": b["audio_side"], "audio_rel_beat": b["audio_rel_beat"],
            "audio_valid": b["audio"]["valid"],
            "video_ctx": torch.cat([s, f], 2),
            "video_side": torch.cat([torch.arange(Ws, device=s.device).clamp(max=1).expand(B, E, Ws), b["frames_side"]], 2),
            "video_rel_time": torch.cat([torch.tensor([-2.0, 2.0], device=s.device).expand(B, E, Ws), b["frames_rel"]], 2),
            "video_valid": torch.cat([b["shots"]["valid"], b["frames_valid"]], 2),
            "kind": b["kind"],
        }


def music_local(pointer: str, t0_s: float, n_frames: int = 50, hz: float = 25.0,
                root: Path = DATA / "analysis") -> np.ndarray:
    """(n_frames, 1024) f16 MERT frames of ``pointer`` = "<set>:<item>" starting at t0_s (zeros outside).

    Serves data/r7/music_local.parquet rows (the L2 adapters' beat-local music tokens; they apply the
    +-0.3 s window themselves via GatedCrossAttnAdapter(window=0.3) with q_time / k_time in seconds).
    """
    out = np.zeros((n_frames, 1024), np.float16)
    if not pointer or ":" not in pointer:
        return out
    s, item = pointer.split(":", 1)
    f = np.load(root / s / f"{item}.npz", mmap_mode=None)
    if "mert_frames" not in f.files:
        return out
    fr = f["mert_frames"]
    i0 = int(round(t0_s * hz))
    lo, hi = max(0, i0), min(len(fr), i0 + n_frames)
    if hi > lo:
        out[lo - i0:hi - i0] = fr[lo:hi]
    return out


# ----------------------------------------------------------------------------- ACE-Step R3
class R3Dataset(torch.utils.data.Dataset):
    """R3 bridge windows from data/r3/<split>.json: stereo float32 audio (44.1 kHz) + repaint range."""

    def __init__(self, split: str = "train", root: Path = DATA / "r3", max_seconds: Optional[float] = None):
        self.samples = json.loads((Path(root) / f"{split}.json").read_text())["samples"]
        self.max_seconds = max_seconds

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> dict:
        import soundfile as sf
        s = self.samples[i]
        y, sr = sf.read(s["audio_path"], dtype="float32", always_2d=True)
        y = y.T
        if self.max_seconds:
            y = y[:, : int(self.max_seconds * sr)]
        return {"audio": y, "sr": sr, "repaint": (s["repaint_start_s"], s["repaint_end_s"]), "caption": s["caption"],
                "lyrics": s["lyrics"], "bpm": s["bpm"], "keyscale": s["keyscale"], "id": Path(s["audio_path"]).stem}


def collate_r3(batch: List[dict]) -> dict:
    n = max(b["audio"].shape[1] for b in batch)
    audio = torch.zeros(len(batch), 2, n)
    for i, b in enumerate(batch):
        audio[i, :, : b["audio"].shape[1]] = torch.from_numpy(b["audio"])
    return {"audio": audio, "lengths": torch.tensor([b["audio"].shape[1] for b in batch]),
            "sr": batch[0]["sr"], "repaint": torch.tensor([b["repaint"] for b in batch], dtype=torch.float32),
            "caption": [b["caption"] for b in batch], "lyrics": [b["lyrics"] for b in batch],
            "bpm": torch.tensor([b["bpm"] for b in batch]), "keyscale": [b["keyscale"] for b in batch],
            "ids": [b["id"] for b in batch]}


__all__ = ["AnalysisStore", "ShotBank", "PlannerDataset", "collate_planner", "CouplerDataset", "collate_coupler",
           "CouplerFrontEnd", "R3Dataset", "collate_r3", "track_int", "music_local", "MUSIC_KEYS", "SHOT_KEYS"]
