"""T12: pre-declared promotion of the ACE-Step LoRA v2 (``runs/ace_lora_v2``) over v1 (``runs/ace_lora``).

``scripts/eval_ace_lora_v2.py`` evaluates the resolved v1 and v2 checkpoints on T06's 60 held-out R3 windows
(same seed 1234 and 8 steps) and writes ``results/T12_ace_promotion.json``. v2 is promoted only if that file
says ``promote: true`` (mean MR-STFT of v2 < v1 over >= 50 paired windows) *and* the evaluated LoRA file is
unchanged (same size and mtime), so a later re-train never slips in without its own evaluation.
Used by ``omnimix.checkpoints.find_ace`` and ``omnimix.pipeline.mix.ace_lora_dir``.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

PROJ = Path(os.environ.get("PROJ", "/cluster/vol1/radutv/omni_records"))
PROMOTION_JSON = PROJ / "results" / "T12_ace_promotion.json"
V1_ROOT = PROJ / "runs" / "ace_lora"
V2_ROOT = PROJ / "runs" / "ace_lora_v2"


def _step(p: Path) -> int:
    try:
        return int(p.name.split("_")[-1])
    except ValueError:
        return -1


def resolve_run(root: Path) -> Optional[Path]:
    """``best`` (lowest held-out loss) else the newest complete ``ckpt_*`` of one run dir (T06 rule)."""
    if (root / "best" / "lora.safetensors").exists():
        return root / "best"
    cks = [p for p in root.glob("ckpt_*") if (p / "lora.safetensors").exists() and (p / "DONE").exists()]
    return max(cks, key=_step) if cks else None


def file_sig(ck: Path) -> Dict[str, Any]:
    """Size (bytes) and mtime (s) of ``<ck>/lora.safetensors``."""
    st = (ck / "lora.safetensors").stat()
    return {"size": st.st_size, "mtime": st.st_mtime}


def promoted_v2(path: Path = PROMOTION_JSON) -> Optional[Path]:
    """The promoted v2 checkpoint dir, or None (no record, not promoted, or the file changed since)."""
    try:
        d = json.loads(path.read_text())
        if not d.get("promote"):
            return None
        ck = PROJ / d["v2_ckpt"]
        sig = file_sig(ck)
        if sig["size"] != d["v2_sig"]["size"] or abs(sig["mtime"] - d["v2_sig"]["mtime"]) > 1.0:
            return None
        return ck
    except Exception:  # noqa: BLE001 - any problem means: no promotion
        return None
