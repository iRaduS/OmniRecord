"""Key / Camelot helpers shared by the analysis stage and the dataset builders.

Key index convention (data contract with ``OmniMixConfig.n_keys = 25``):
  0..11  = C, C#, D, ..., B major
  12..23 = C, C#, D, ..., B minor
  24     = unknown
"""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

PITCH_CLASSES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
KEY_UNKNOWN = 24

# Krumhansl-Kessler probe-tone profiles (C major / C minor).
KK_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KK_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

# Camelot number of each major key's tonic pitch class (8B = C major); minor = relative minor.
_CAMELOT_MAJOR = {0: 8, 7: 9, 2: 10, 9: 11, 4: 12, 11: 1, 6: 2, 1: 3, 8: 4, 3: 5, 10: 6, 5: 7}


def key_name(idx: int) -> str:
    """'A minor', 'C# major' or 'unknown'."""
    if idx < 0 or idx >= KEY_UNKNOWN:
        return "unknown"
    return f"{PITCH_CLASSES[idx % 12]} {'minor' if idx >= 12 else 'major'}"


def ace_keyscale(idx: int) -> str:
    """ACE-Step ``keyscale`` string, e.g. 'A minor' (empty string if unknown)."""
    return "" if idx < 0 or idx >= KEY_UNKNOWN else key_name(idx)


def camelot(idx: int) -> Tuple[int, str]:
    """(number 1..12, 'A' minor | 'B' major); (0, '') for unknown."""
    if idx < 0 or idx >= KEY_UNKNOWN:
        return 0, ""
    pc, minor = idx % 12, idx >= 12
    if minor:
        return _CAMELOT_MAJOR[(pc + 3) % 12], "A"  # relative major is 3 semitones up
    return _CAMELOT_MAJOR[pc], "B"


def camelot_str(idx: int) -> str:
    n, l = camelot(idx)
    return f"{n}{l}" if n else "?"


def camelot_distance(a: int, b: int) -> int:
    """Steps on the Camelot wheel: |number difference| (circular) + 1 if the letter differs.

    Unknown keys give a large distance (99) so they never pass a compatibility filter.
    """
    na, la = camelot(a)
    nb, lb = camelot(b)
    if not na or not nb:
        return 99
    d = abs(na - nb) % 12
    return min(d, 12 - d) + (la != lb)


def transpose_key(idx: int, semitones: int) -> int:
    """Key index after a pitch shift of ``semitones``."""
    if idx < 0 or idx >= KEY_UNKNOWN:
        return KEY_UNKNOWN
    return (idx // 12) * 12 + (idx % 12 + semitones) % 12


_MANIFESTS = {"a1": "a1_music.csv", "e": "v1e_edits.csv", "v1": "v1e_edits.csv", "r": "r_mixes.csv"}
_SPLIT_CACHE: Dict[str, Dict[str, Tuple[str, str]]] = {}


def manifest_info(set_name: str, item_id: str,
                  manifest_dir: str | Path = Path(__file__).resolve().parents[3] / "data" / "manifests"
                  ) -> Tuple[str, str]:
    """(split, tier) of an item from ``data/manifests/*.csv``.

    split is 'train' | 'val' | 'demo_test' (A1 demo tracks: never use for training).
    Items missing from the manifest fall back to a stable md5 split (10 % val) and tier 'T2'.
    """
    if set_name not in _SPLIT_CACHE:
        table: Dict[str, Tuple[str, str]] = {}
        f = Path(manifest_dir) / _MANIFESTS.get(set_name, "")
        if f.is_file():
            with open(f, newline="") as fh:
                for row in csv.DictReader(fh):
                    table[row["id"]] = (row.get("split") or "train", row.get("tier") or "T2")
        _SPLIT_CACHE[set_name] = table
    if item_id in _SPLIT_CACHE[set_name]:
        return _SPLIT_CACHE[set_name][item_id]
    h = int(hashlib.md5(item_id.encode()).hexdigest()[:8], 16)
    return ("val" if h % 10 == 0 else "train"), "T2"


def ks_key(chroma_mean: np.ndarray) -> Tuple[int, float, float]:
    """Krumhansl-Schmuckler key from a 12-bin mean chroma (C first).

    Returns (key_idx, best correlation r, margin of best over the best key that is not
    the same or the relative key).
    """
    c = np.asarray(chroma_mean, dtype=np.float64)
    if not np.isfinite(c).all() or c.std() < 1e-9:
        return KEY_UNKNOWN, 0.0, 0.0
    scores = np.empty(24)
    for pc in range(12):
        scores[pc] = np.corrcoef(c, np.roll(KK_MAJOR, pc))[0, 1]
        scores[12 + pc] = np.corrcoef(c, np.roll(KK_MINOR, pc))[0, 1]
    best = int(np.argmax(scores))
    rel = transpose_key(best, -3) + 12 if best < 12 else transpose_key(best, 3) - 12
    others = [s for k, s in enumerate(scores) if k not in (best, rel)]
    return best, float(scores[best]), float(scores[best] - max(others))
