"""Checkpoint resolution for the final run (T10): every learned part -> its checkpoint or its fallback.

Components (SPEC §1 D1) and their fallbacks (SPEC §1 "each trained component must have a working fallback"):

| key | learned | checkpoint rule | fallback |
|---|---|---|---|
| ``video_lora`` (L1) | Wan2.2-Fun-5B-InP + L1 LoRA | ``runs/L1/final`` if it has the kohya LoRA file, else the newest ``runs/L1/checkpoint-*`` with it | base Wan2.2-Fun-5B-InP |
| ``video_adapters`` (L2) | gated adapters on L1 | newest ``runs/L2/checkpoint-*`` with a weight file, and ``scripts/gen_bridges_l2.py`` present, and L1 used | adapters off (L1 only) |
| ``ace_lora`` | ACE-Step 1.5 + LoRA | T13 rule (``omnimix.ace_choice``) if re-scored, else ``runs/ace_lora/best``, else newest ``ckpt_*`` | ACE-Step base |
| ``planner_coupler`` | planner + coupler | ``runs/planner/best.pt`` and ``runs/coupler/best.pt`` | rules planner |
| ``tagger`` | Qwen3-VL-8B + tagger LoRA | newest ``runs/tagger/{final,best,checkpoint-*}`` with an adapter file, and ``src/omnimix/tagger.py`` | SigLIP 2 zero-shot tags |

These rules mirror the pipeline's own resolution (``pipeline.bridges.l1_checkpoint`` / ``l2_checkpoint``,
``pipeline.mix.ace_lora_dir``, ``pipeline.edit.resolve_planner``), so the switches written here make
``omnimix render`` pick the same files; ``final_summary`` cross-checks them against each render's
``plan_debug.json``.

**Gates (SPEC §7):** if an evaluation of *the same* checkpoint exists and the learned part misses its
pre-registered expectation, the part falls back. Stale evidence (another checkpoint) is recorded, not applied.
``OMX_NO_GATES=1`` disables the gates. Overrides: ``OMX_L1_CKPT``, ``OMX_L2_CKPT``, ``OMX_ACE_CKPT``,
``OMX_TAGGER_CKPT`` (paths).

CLI: ``python -m omnimix.checkpoints [--out results/fallback_matrix.json] [--print]``.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJ = Path(os.environ.get("PROJ", "/cluster/vol1/radutv/omni_records"))
KOHYA = "lora_diffusion_pytorch_model_compatible_with_comfyui.safetensors"
MATRIX_PATH = PROJ / "results" / "fallback_matrix.json"
WEIGHT_GLOBS = ("*.safetensors", "*.pt", "*.bin", "*.pth")


def _step(p: Path) -> int:
    """Training step from a checkpoint dir name (``checkpoint-1500``, ``ckpt_007500``); -1 if none."""
    m = re.search(r"(\d+)$", p.name)
    return int(m.group(1)) if m else -1


def _has_weights(d: Path) -> bool:
    return d.is_dir() and any(any(d.glob(g)) for g in WEIGHT_GLOBS)


def _rel(p: Optional[Path]) -> Optional[str]:
    if p is None:
        return None
    try:
        return str(Path(p).resolve().relative_to(PROJ))
    except ValueError:
        return str(p)


def _mtime(p: Optional[Path]) -> Optional[str]:
    if p is None or not Path(p).exists():
        return None
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(Path(p).stat().st_mtime))


def _env_path(name: str) -> Optional[Path]:
    v = os.environ.get(name, "").strip()
    return Path(v) if v else None


# ----------------------------------------------------------------------------------------------- finders
def find_l1(root: Optional[Path] = None) -> Optional[Path]:
    """Final L1 LoRA dir (contains the kohya LoRA file), or None."""
    root = root or PROJ / "runs" / "L1"
    ov = _env_path("OMX_L1_CKPT")
    if ov is not None:
        return ov if (ov / KOHYA).exists() or ov.suffix == ".safetensors" else None
    if (root / "final" / KOHYA).exists():
        return root / "final"
    cks = [p for p in root.glob("checkpoint-*") if (p / KOHYA).exists()]
    return max(cks, key=_step) if cks else None


def find_l2(root: Optional[Path] = None) -> Optional[Path]:
    """Newest L2 adapter checkpoint with weights, usable only if ``scripts/gen_bridges_l2.py`` exists."""
    root = root or PROJ / "runs" / "L2"
    if not (PROJ / "scripts" / "gen_bridges_l2.py").exists():
        return None
    ov = _env_path("OMX_L2_CKPT")
    if ov is not None:
        return ov if _has_weights(ov) else None
    cks = [p for p in root.glob("checkpoint-*") if _has_weights(p)]
    return max(cks, key=_step) if cks else None


_ACE_CHOICE: Optional[Dict[str, Any]] = None       # last T13 decision seen by find_ace (for the matrix)


def find_ace(root: Optional[Path] = None) -> Optional[Path]:
    """ACE-Step LoRA. T13: if ``results/T13_ace_rescore.csv`` exists, ``omnimix.ace_choice`` decides (None = base).
    Otherwise (pre-T13): promoted T12 v2, else ``best`` (lowest held-out loss), else the newest complete ``ckpt_*``."""
    root = root or PROJ / "runs" / "ace_lora"
    ov = _env_path("OMX_ACE_CKPT")
    if ov is not None:
        return ov if (ov / "lora.safetensors").exists() else None
    global _ACE_CHOICE
    _ACE_CHOICE = None
    from omnimix import ace_choice
    if root == PROJ / "runs" / "ace_lora" and ace_choice.PROJ == PROJ:   # T13: rule on the matched re-score
        ck, rec = ace_choice.chosen_ace()
        if rec is not None:
            _ACE_CHOICE = {k: rec[k] for k in ("decision", "ckpt", "rule")}
            return ck                              # None = the rule chose the ACE-Step base model
    if root == PROJ / "runs" / "ace_lora":         # T12: v2 only if promoted on T06's held-out windows
        from omnimix.ace_promotion import promoted_v2
        v2 = promoted_v2()
        if v2 is not None:
            return v2
    if (root / "best" / "lora.safetensors").exists():
        return root / "best"
    cks = [p for p in root.glob("ckpt_*") if (p / "lora.safetensors").exists()]
    return max(cks, key=_step) if cks else None


def find_planner() -> Optional[Dict[str, Path]]:
    """Planner and coupler ``best.pt`` (both needed), or None."""
    p, c = PROJ / "runs" / "planner" / "best.pt", PROJ / "runs" / "coupler" / "best.pt"
    return {"planner": p, "coupler": c} if p.exists() and c.exists() else None


def find_tagger(root: Optional[Path] = None) -> Optional[Path]:
    """Tagger LoRA dir (PEFT adapter file) if ``src/omnimix/tagger.py`` exists, else None."""
    root = root or PROJ / "runs" / "tagger"
    if not (PROJ / "src" / "omnimix" / "tagger.py").exists():
        return None
    ov = _env_path("OMX_TAGGER_CKPT")
    if ov is not None:
        return ov if _has_weights(ov) else None
    for name in ("final", "best"):
        if _has_weights(root / name):
            return root / name
    cks = [p for p in root.glob("checkpoint-*") if _has_weights(p)]
    return max(cks, key=_step) if cks else None


# ----------------------------------------------------------------------------------------------- gates
def _gate_ace(ck: Path) -> Dict[str, Any]:
    """T06 expectation: LoRA MR-STFT < base on held-out R3 windows (``results/T06_ace_eval/metrics.json``)."""
    src = PROJ / "results" / "T06_ace_eval" / "metrics.json"
    if not src.exists():
        return {"status": "no_evidence", "source": _rel(src)}
    m = json.loads(src.read_text())
    ev_ck = str(m.get("ckpt", ""))
    best_json = ck / "best.json"
    names = {ck.name, str(ck), _rel(ck)}
    if best_json.exists():                         # runs/ace_lora/best records which ckpt it copies
        try:
            b = json.loads(best_json.read_text())
            names |= {str(v) for v in b.values() if isinstance(v, (str, int))}
        except Exception:  # noqa: BLE001
            pass
    same = bool(ev_ck) and any(ev_ck == n or ev_ck.endswith(str(n)) or str(n).endswith(ev_ck) for n in names if n)
    passed = bool(m.get("expectation_lora_mrstft_lt_base"))
    return {"status": ("passed" if passed else "failed") if same else "stale_evidence",
            "evidence_ckpt": ev_ck, "expectation": "LoRA MR-STFT < base", "passed": passed, "source": _rel(src),
            "applies": same}


def _gate_l1(ck: Path) -> Dict[str, Any]:
    """SPEC §7: L1 endpoint LPIPS <= base, from ``results/eval_bridges_summary.json`` (same L1 checkpoint)."""
    src = PROJ / "results" / "eval_bridges_summary.json"
    if not src.exists():
        return {"status": "no_evidence", "source": _rel(src)}
    s = json.loads(src.read_text())
    ev_ck = (s.get("variants", {}).get("l1", {}) or {}).get("ckpt")
    try:
        lb = s["metrics"]["base"]["endpoint_lpips"]["mean"]
        ll = s["metrics"]["l1"]["endpoint_lpips"]["mean"]
    except (KeyError, TypeError):
        return {"status": "no_evidence", "source": _rel(src)}
    same = ev_ck is not None and Path(ev_ck).name == ck.name
    passed = ll <= lb
    return {"status": ("passed" if passed else "failed") if same else "stale_evidence", "evidence_ckpt": ev_ck,
            "expectation": "L1 endpoint LPIPS <= base", "base": lb, "l1": ll, "passed": passed,
            "source": _rel(src), "applies": same}


def _gate_planner() -> Dict[str, Any]:
    """T05 expectation rows of ``results/planner_coupler_eval.csv`` (cut beat-hit >= 0.95)."""
    src = PROJ / "results" / "planner_coupler_eval.csv"
    if not src.exists():
        return {"status": "no_evidence", "source": _rel(src)}
    rows = [r for r in csv.DictReader(open(src)) if r.get("metric", "").startswith("cut beat-hit")]
    if not rows:
        return {"status": "no_evidence", "source": _rel(src)}
    passed = all(str(r.get("expectation_met_learned")).lower() == "true" for r in rows)
    return {"status": "passed" if passed else "failed", "expectation": "cut beat-hit rate >= 0.95 (+-70 ms)",
            "passed": passed, "source": _rel(src), "applies": True}


# ----------------------------------------------------------------------------------------------- resolve
def resolve_all(gates: Optional[bool] = None) -> Dict[str, Any]:
    """Resolve every component -> {learned, used, ckpt, fallback, reason, gate} plus the pipeline switches."""
    if gates is None:
        gates = os.environ.get("OMX_NO_GATES", "0") != "1"
    comp: Dict[str, Dict[str, Any]] = {}

    def gate_fails(g: Dict[str, Any]) -> bool:
        return bool(gates and g.get("applies") and g.get("status") == "failed")

    l1 = find_l1()
    g = _gate_l1(l1) if l1 else {"status": "n/a"}
    l1_ok = l1 is not None and not gate_fails(g)
    comp["video_lora"] = {"learned": l1_ok, "used": "lora" if l1_ok else "base", "ckpt": _rel(l1),
                          "step": _step(l1) if l1 else None, "ckpt_mtime": _mtime(l1),
                          "fallback": "base Wan2.2-Fun-5B-InP", "gate": g,
                          "reason": ("L1 LoRA found" if l1_ok else "no L1 checkpoint with the kohya LoRA file"
                                     if l1 is None else "gate failed: L1 endpoint LPIPS > base")}
    l2 = find_l2()
    l2_ok = l2 is not None and l1_ok
    reason = ("L2 adapters found" if l2_ok else
              "no scripts/gen_bridges_l2.py" if not (PROJ / "scripts" / "gen_bridges_l2.py").exists() else
              "no runs/L2/checkpoint-* with weights" if l2 is None else "L1 not used (adapters sit on L1)")
    comp["video_adapters"] = {"learned": l2_ok, "used": "on" if l2_ok else "off", "ckpt": _rel(l2),
                              "step": _step(l2) if l2 else None, "ckpt_mtime": _mtime(l2),
                              "fallback": "adapters off (L1 LoRA only)", "gate": {"status": "no_evidence"},
                              "reason": reason}
    ace = find_ace()
    g = _gate_ace(ace) if ace else {"status": "n/a"}
    ace_ok = ace is not None and not gate_fails(g)
    comp["ace_lora"] = {"learned": ace_ok, "used": "lora" if ace_ok else "base", "ckpt": _rel(ace),
                        "ckpt_mtime": _mtime(ace / "lora.safetensors") if ace else None,
                        "fallback": "ACE-Step 1.5 base (DSP mix if ACE fails at run time)", "gate": g,
                        "choice_t13": _ACE_CHOICE,
                        "reason": ("ACE LoRA found" if ace_ok else
                                   "T13 rule chose the ACE-Step base model" if ace is None and _ACE_CHOICE
                                   else "no ACE LoRA checkpoint" if ace is None
                                   else "gate failed: LoRA MR-STFT >= base")}
    pl = find_planner()
    g = _gate_planner() if pl else {"status": "n/a"}
    pl_ok = pl is not None and not gate_fails(g)
    comp["planner_coupler"] = {"learned": pl_ok, "used": "learned" if pl_ok else "rules",
                               "ckpt": {k: _rel(v) for k, v in pl.items()} if pl else None,
                               "ckpt_mtime": {k: _mtime(v) for k, v in pl.items()} if pl else None,
                               "fallback": "rules planner (omnimix.rules)", "gate": g,
                               "reason": ("planner + coupler best.pt found" if pl_ok else
                                          "missing runs/planner/best.pt or runs/coupler/best.pt" if pl is None
                                          else "gate failed")}
    tg = find_tagger()
    has_hook = (PROJ / "src" / "omnimix" / "tagger.py").exists()
    comp["tagger"] = {"learned": tg is not None, "used": "lora" if tg is not None else "siglip", "ckpt": _rel(tg),
                      "step": _step(tg) if tg else None, "ckpt_mtime": _mtime(tg),
                      "fallback": "SigLIP 2 zero-shot tags", "gate": {"status": "no_evidence"},
                      "reason": ("tagger LoRA found" if tg is not None else
                                 "no src/omnimix/tagger.py (T07 hook)" if not has_hook
                                 else "no runs/tagger checkpoint with adapter weights")}
    switches = {"--planner": comp["planner_coupler"]["used"], "--video-bridges": comp["video_lora"]["used"],
                "--adapters": comp["video_adapters"]["used"], "--audio-bridges": comp["ace_lora"]["used"],
                "--tagger": comp["tagger"]["used"]}
    return {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "gates_enabled": bool(gates),
            "components": comp, "pipeline_switches": switches,
            "n_learned": sum(c["learned"] for c in comp.values()), "n_components": len(comp),
            "eval_variants": {"bridges": {"base": True, "l1": comp["video_lora"]["ckpt"] is not None,
                                          "l1_l2": comp["video_adapters"]["learned"]},
                              "audio": {"dsp": True, "ace_base": True, "ace_lora": ace is not None}}}


def write_matrix(out: Path = MATRIX_PATH, gates: Optional[bool] = None) -> Dict[str, Any]:
    """Resolve and write the fallback matrix JSON (atomic). Returns it."""
    m = resolve_all(gates)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(m, indent=1))
    os.replace(tmp, out)
    return m


def table(m: Dict[str, Any]) -> List[str]:
    """Markdown table lines of a matrix."""
    out = ["| component | learned? | used | checkpoint | reason |", "|---|---|---|---|---|"]
    for k, c in m["components"].items():
        out.append(f"| {k} | {'yes' if c['learned'] else 'FALLBACK'} | {c['used']} | {c['ckpt']} | {c['reason']} |")
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=MATRIX_PATH)
    ap.add_argument("--no-gates", action="store_true")
    ap.add_argument("--print", action="store_true", help="print the markdown table")
    ap.add_argument("--switches", action="store_true", help="print only the omnimix render switches")
    a = ap.parse_args(argv)
    m = write_matrix(a.out, gates=False if a.no_gates else None)
    if a.switches:
        print(" ".join(f"{k} {v}" for k, v in m["pipeline_switches"].items()))
    elif a.print:
        print("\n".join(table(m)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
