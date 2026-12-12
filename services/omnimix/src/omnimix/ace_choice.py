"""T13: ACE-Step checkpoint choice, evaluated at resolution time (pre-declared rule).

Candidates: v1 ``lora`` (newest ``runs/ace_lora/ckpt_*``), v1 ``lora_best`` (``runs/ace_lora/best``) and, once its
T12 evaluation file exists (``results/T12_ace_promotion.json`` or ``results/T12_ace_v2_eval.csv``), T12's ``v2``.
Inputs: ``results/T13_ace_rescore.csv`` (``scripts/t13_ace_rescore.py``: T06's 60 held-out windows, seed 1234,
8 steps, bridge loudness matching on). ``scripts/eval_ace_lora.sh`` re-scores ``v2`` right after T12's v2 evaluation,
so v2 enters the same rule without a code change.

**Rule (declared before the re-scored numbers were seen):** among candidates with >= 50 scored windows, NaN rate 0,
an unchanged LoRA file (size and mtime as scored) and mean |LUFS dip - ground-truth dip| <= 1.5 dB, take the lowest
mean MR-STFT; if none qualifies, use the ACE-Step base model.

No re-score file at all -> ``None`` from :func:`chosen_ace` (callers keep their pre-T13 behaviour).
Every call of :func:`write_choice` records inputs and decision in ``results/T13_ace_choice.json``.
"""
from __future__ import annotations

import csv
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

PROJ = Path(os.environ.get("PROJ", "/cluster/vol1/radutv/omni_records"))
RESCORE_CSV = PROJ / "results" / "T13_ace_rescore.csv"
CHOICE_JSON = PROJ / "results" / "T13_ace_choice.json"
V2_EVAL_FILES = (PROJ / "results" / "T12_ace_promotion.json", PROJ / "results" / "T12_ace_v2_eval.csv")
MIN_WINDOWS = 50
MAX_DIP_ERR_DB = 1.5
RULE = (f"lowest mean MR-STFT among candidates with >= {MIN_WINDOWS} scored windows, NaN rate 0, unchanged LoRA file "
        f"and mean |LUFS dip - GT dip| <= {MAX_DIP_ERR_DB} dB (loudness matching on); otherwise ACE-Step base")


def _f(v: Any) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def arm_stats(rows: list, ckpt_dir: Optional[Path]) -> Dict[str, Any]:
    """Summary of one arm's re-score rows: n, NaN rate, mean MR-STFT, mean |dip - GT dip| (dB), file check."""
    n = len(rows)
    n_nan = sum(str(r.get("nan")).lower() == "true" for r in rows)
    ok = [r for r in rows if str(r.get("ok")).lower() == "true"]
    mr = [_f(r["mrstft"]) for r in ok if math.isfinite(_f(r.get("mrstft")))]
    de = [abs(_f(r["lufs_dip"]) - _f(r["gt_lufs_dip"])) for r in ok
          if math.isfinite(_f(r.get("lufs_dip"))) and math.isfinite(_f(r.get("gt_lufs_dip")))]
    dip = [_f(r["lufs_dip"]) for r in ok if math.isfinite(_f(r.get("lufs_dip")))]
    file_ok = False
    if ckpt_dir is not None and (ckpt_dir / "lora.safetensors").exists() and rows:
        st = (ckpt_dir / "lora.safetensors").stat()
        file_ok = all(int(_f(r["lora_size"])) == st.st_size and abs(_f(r["lora_mtime"]) - st.st_mtime) <= 1.0
                      for r in rows)
    return {"ckpt": rows[0]["ckpt"] if rows else None, "n_windows": n, "n_ok": len(ok), "n_nan": n_nan,
            "nan_rate": n_nan / n if n else None, "mrstft_mean": sum(mr) / len(mr) if mr else None,
            "mrstft_raw_mean": (lambda v: sum(v) / len(v) if v else None)(
                [_f(r["mrstft_raw"]) for r in ok if math.isfinite(_f(r.get("mrstft_raw")))]),
            "lufs_dip_mean": sum(dip) / len(dip) if dip else None,
            "dip_abs_err_mean": sum(de) / len(de) if de else None, "file_unchanged": file_ok}


def evaluate(csv_path: Path = RESCORE_CSV) -> Optional[Dict[str, Any]]:
    """Apply the rule to the re-score file -> record (``decision`` in {lora, lora_best, v2, base}), or None."""
    if not csv_path.exists():
        return None
    rows = list(csv.DictReader(open(csv_path)))
    by: Dict[str, list] = {}
    for r in rows:
        by.setdefault(r["arm"], []).append(r)
    v2_eval = [str(p.relative_to(PROJ)) for p in V2_EVAL_FILES if p.exists()]
    cands: Dict[str, Dict[str, Any]] = {}
    for arm in ("lora", "lora_best", "v2"):
        if arm == "v2" and not v2_eval:
            cands[arm] = {"eligible": False, "why": "no T12 v2 evaluation file yet"}
            continue
        if arm not in by:
            cands[arm] = {"eligible": False, "why": "not re-scored with loudness matching (yet)"}
            continue
        ck = PROJ / by[arm][0]["ckpt"]
        st = arm_stats(by[arm], ck)
        why = []
        if st["n_windows"] < MIN_WINDOWS:
            why.append(f"only {st['n_windows']} windows")
        if st["n_nan"]:
            why.append(f"NaN rate {st['nan_rate']:.3f} > 0")
        if st["dip_abs_err_mean"] is None or st["dip_abs_err_mean"] > MAX_DIP_ERR_DB:
            why.append(f"mean |dip - GT dip| {st['dip_abs_err_mean']} > {MAX_DIP_ERR_DB} dB")
        if not st["file_unchanged"]:
            why.append("LoRA file changed or missing since the re-score")
        if st["mrstft_mean"] is None:
            why.append("no finite MR-STFT")
        cands[arm] = {**st, "eligible": not why, "why": "; ".join(why) or "qualifies"}
    elig = {k: v for k, v in cands.items() if v["eligible"]}
    decision = min(elig, key=lambda k: elig[k]["mrstft_mean"]) if elig else "base"
    return {"rule": RULE, "inputs": str(csv_path.relative_to(PROJ)) if csv_path.is_relative_to(PROJ) else str(csv_path),
            "v2_eval_files": v2_eval, "candidates": cands, "decision": decision,
            "ckpt": cands[decision]["ckpt"] if decision != "base" else None,
            "reference_t06_unmatched": {"base": {"mrstft": 3.23, "lufs_dip": 0.12, "nan": "0/60"},
                                        "lora": {"mrstft": 2.76, "lufs_dip": 0.73, "nan": "1/60"},
                                        "lora_best": {"mrstft": 2.46, "lufs_dip": 4.83, "nan": "0/60"},
                                        "source": "results/ace_lora_eval.csv (T06, matching off)"},
            "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}


def write_choice(out: Path = CHOICE_JSON) -> Optional[Dict[str, Any]]:
    """Evaluate and write the record atomically (no file written if there is no re-score yet)."""
    rec = evaluate()
    if rec is None:
        return None
    try:
        tmp = out.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(rec, indent=1, default=str))
        os.replace(tmp, out)
    except OSError:
        pass
    return rec


def chosen_ace() -> Tuple[Optional[Path], Optional[Dict[str, Any]]]:
    """(LoRA dir to use or None for base, record) by the rule; (None, None) if there is no re-score file."""
    rec = write_choice()
    if rec is None:
        return None, None
    return (PROJ / rec["ckpt"] if rec["ckpt"] else None), rec


if __name__ == "__main__":
    r = write_choice()
    print(json.dumps({k: r[k] for k in ("decision", "ckpt")} if r else {"decision": "no re-score file"}))
