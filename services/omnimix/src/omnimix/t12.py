"""T12 helpers: class-balanced / focal video-transition loss for the planner, macro-F1 of the
video-transition classes at cuts, and the opt-in bridge end-frame blend.

Everything here is opt-in: ``scripts/train_planner.py`` uses it only with ``--vtrans-loss
balanced|focal``; the pipeline uses :func:`end_blend` only with ``--bridge-end-blend N`` (N > 0).
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from omnimix.core import IGNORE, VIDEO_TRANSITIONS, planner_loss

#: weight of the vtrans term inside ``core.planner_loss`` (its default), used to swap the term
VTRANS_W = 0.5


def class_counts(targets: Iterable[torch.Tensor], n_classes: int = len(VIDEO_TRANSITIONS)) -> np.ndarray:
    """Counts of each video-transition class over target tensors (IGNORE entries skipped)."""
    c = np.zeros(n_classes, dtype=np.int64)
    for t in targets:
        t = t.reshape(-1)
        t = t[t != IGNORE]
        if t.numel():
            c += np.bincount(t.cpu().numpy(), minlength=n_classes)[:n_classes]
    return c


def balanced_weights(counts: np.ndarray, power: float = 1.0, max_w: float = 20.0) -> torch.Tensor:
    """Inverse-frequency class weights ``(N / (K n_c))**power`` over the K classes present, clipped to
    ``max_w`` and renormalised so that the mean weight per *training sample* is 1. Absent classes get 1."""
    counts = np.asarray(counts, dtype=np.float64)
    present = counts > 0
    w = np.ones_like(counts)
    if present.any():
        n, k = counts.sum(), present.sum()
        w[present] = np.minimum((n / (k * counts[present])) ** power, max_w)
        w[present] /= (w[present] * counts[present]).sum() / n
    return torch.tensor(w, dtype=torch.float32)


def vtrans_loss(logits: torch.Tensor, target: torch.Tensor, mode: str = "ce",
                weights: Optional[torch.Tensor] = None, gamma: float = 2.0) -> torch.Tensor:
    """Video-transition loss over (..., C) logits and (...) long targets with IGNORE entries.

    ``ce``: plain cross-entropy (= ``core._masked_ce``); ``balanced``: class-weighted CE (weighted mean);
    ``focal``: focal loss ``-(alpha_y) (1 - p_y)**gamma log p_y`` (alpha = ``weights`` if given), mean
    over valid entries. Computed in fp32."""
    lg = logits.reshape(-1, logits.shape[-1]).float()
    y = target.reshape(-1)
    ok = y != IGNORE
    if not ok.any():
        return logits.sum() * 0.0
    lg, y = lg[ok], y[ok]
    w = weights.to(lg.device) if weights is not None else None
    if mode == "ce":
        return F.cross_entropy(lg, y)
    if mode == "balanced":
        return F.cross_entropy(lg, y, weight=w)
    if mode == "focal":
        logp = F.log_softmax(lg, -1).gather(1, y[:, None])[:, 0]
        loss = -((1.0 - logp.exp()) ** gamma) * logp
        if w is not None:
            loss = loss * w[y]
            return loss.sum() / w[y].sum()
        return loss.mean()
    raise ValueError(f"unknown vtrans loss mode {mode!r}")


def planner_loss_t12(out: Dict[str, torch.Tensor], tgt: Dict[str, torch.Tensor], beat_valid: torch.Tensor,
                     mode: str = "ce", weights: Optional[torch.Tensor] = None,
                     gamma: float = 2.0) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """``core.planner_loss`` with its vtrans term replaced by :func:`vtrans_loss` (same term weight)."""
    loss, L = planner_loss(out, tgt, beat_valid)
    if mode != "ce" and "vtrans" in tgt and "vtrans" in L:
        new = vtrans_loss(out["vtrans_logits"], tgt["vtrans"], mode, weights, gamma)
        loss = loss + VTRANS_W * (new - L["vtrans"])
        L = {**L, "vtrans": new}
    return loss, L


def macro_f1(y_true: Sequence[int], y_pred: Sequence[int],
             labels: Optional[Sequence[int]] = None) -> Dict[str, object]:
    """Macro-F1 over ``labels`` (default: union of the classes in targets and predictions, as sklearn),
    with per-class precision/recall/F1/support and the confusion matrix (rows = true)."""
    yt, yp = np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)
    labs = sorted(set(yt.tolist()) | set(yp.tolist())) if labels is None else list(labels)
    per: Dict[str, Dict[str, float]] = {}
    f1s: List[float] = []
    for c in labs:
        tp = int(((yt == c) & (yp == c)).sum())
        fp = int(((yt != c) & (yp == c)).sum())
        fn = int(((yt == c) & (yp != c)).sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        f1s.append(f)
        per[VIDEO_TRANSITIONS[c] if 0 <= c < len(VIDEO_TRANSITIONS) else str(c)] = {
            "precision": p, "recall": r, "f1": f, "support": int((yt == c).sum()), "n_pred": int((yp == c).sum())}
    k = len(VIDEO_TRANSITIONS)
    conf = np.zeros((k, k), dtype=int)
    for a, b in zip(yt, yp):
        if 0 <= a < k and 0 <= b < k:
            conf[a, b] += 1
    return {"macro_f1": float(np.mean(f1s)) if f1s else 0.0, "labels": [VIDEO_TRANSITIONS[c] for c in labs],
            "per_class": per, "accuracy": float((yt == yp).mean()) if len(yt) else 0.0, "n": int(len(yt)),
            "confusion": conf.tolist()}


def end_blend(frames: np.ndarray, target: np.ndarray, n: int) -> np.ndarray:
    """Crossfade the last ``n`` frames of a generated bridge toward the real next-shot frame.

    frames (T, H, W, 3) uint8 or float, target (H, W, 3) same scale. Frame ``T-n+i`` (i = 0..n-1) gets
    weight ``(i+1)/(n+1)`` on ``target`` (linear ramp; the last frame is not a pure copy, so the cut into
    the real shot is still a crossfade). ``n <= 0`` returns the input unchanged."""
    if n <= 0:
        return frames
    n = min(n, len(frames))
    out = frames.astype(np.float32).copy()
    tg = target.astype(np.float32)
    for i in range(n):
        a = (i + 1) / (n + 1)
        j = len(frames) - n + i
        out[j] = (1 - a) * out[j] + a * tg
    if frames.dtype == np.uint8:
        return np.clip(np.rint(out), 0, 255).astype(np.uint8)
    return out.astype(frames.dtype)
