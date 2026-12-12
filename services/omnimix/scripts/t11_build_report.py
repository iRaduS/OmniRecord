#!/usr/bin/env python3
"""T11: render report templates whose numbers are pulled from result files, with citations.

A placeholder ``{{ALIAS:selector|fmt}}`` is replaced by the value at ``selector`` in the file bound to
``ALIAS`` (or ``{{path/to/file.json:selector|fmt}}``), formatted with the Python format spec ``fmt``
(default ``.3f``), followed by a citation link ``[§](relative/path#selector)`` understood by
``scripts/check_report_numbers.py``. A value that is a dict with ``mean`` (or ``mean_diff``) and ``ci95``
renders as ``mean [lo, hi]``. ``|pct`` multiplies nothing - shares are printed as shares.

Usage: ``python scripts/t11_build_report.py`` renders every ``scripts/t11/**/*.tmpl.md`` to the output
path written on its first line (``<!-- out: reports/FINAL_REPORT.md -->``).
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Any

PROJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ / "scripts"))
from check_report_numbers import resolve  # noqa: E402

ALIASES = {
    "FS": "results/final_summary.json",
    "FM": "results/fallback_matrix.json",
    "EB": "results/eval_bridges_summary.json",
    "EA": "results/eval_audio_summary.json",
    "PC": "results/planner_coupler_eval.csv",
    "ACE": "results/T06_ace_eval/metrics.json",
    "PROMO": "results/T12_ace_promotion.json",
    "T13": "results/T13_ace_choice.json",
    "TAG": "results/T07_tagger_eval/metrics.json",
    "LAB": "results/T07_labels/metrics.json",
    "CMP": "results/T11/compute.json",
    "DATA": "results/T11/data_counts.json",
    "FIG": "results/T11/figures.json",
    "L2S": "runs/L2/summary.json",
    "PLOG": "runs/planner/log.jsonl",
    "CLOG": "runs/coupler/log.jsonl",
    "TAGRUN": "runs/tagger/run_summary_1797088258.json",
    "ACEV1": "runs/ace_lora/loss.jsonl",
    "ACEV2": "runs/ace_lora_v2/loss.jsonl",
    "L1G": "runs/L1/guard_stop.json",
    "L2G": "runs/L2/guard_stop.json",
    "T12P": "results/T12_planner_compare_focal.json",
    "T14": "results/T14_diversity.json",
    "T15": "results/T15_tempo.json",
}
PH = re.compile(r"\{\{([^:}|]+):([^}|]+)(?:\|([^}]*))?\}\}")


def fmt_val(v: Any, spec: str) -> str:
    """Format a scalar with ``spec`` (``d`` specs round to int first)."""
    v = float(v) if not isinstance(v, (int, float)) or isinstance(v, bool) else v
    if spec.endswith("d"):
        v = int(round(v))
    out = format(v, spec)
    return "0" + out[2:] if out.startswith("-0") and float(out) == 0 else out


def render(tmpl: Path) -> tuple[Path, int]:
    """Render one template; return (output path, number of placeholders)."""
    text = tmpl.read_text()
    first, body = text.split("\n", 1)
    out = PROJ / re.search(r"out:\s*(\S+)", first).group(1)
    n = 0

    def sub(m: re.Match) -> str:
        nonlocal n
        n += 1
        alias, sel, spec = m.group(1).strip(), m.group(2).strip(), (m.group(3) or ".3f").strip()
        rel_file = ALIASES.get(alias, alias)
        val = resolve(PROJ / rel_file, sel)
        link = os.path.relpath(PROJ / rel_file, out.parent)
        mkey = next((k for k in ("mean", "mean_diff") if isinstance(val, dict) and k in val), None)
        if mkey:
            s = fmt_val(val[mkey], spec)
            if val.get("ci95") and None not in val["ci95"]:
                s += f" [{fmt_val(val['ci95'][0], spec)}, {fmt_val(val['ci95'][1], spec)}]"
        else:
            s = fmt_val(val, spec)
        return f"{s} [§]({link}#{sel})"

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(PH.sub(sub, body))
    return out, n


def main() -> None:
    """Render all templates under scripts/t11/."""
    for t in sorted((PROJ / "scripts/t11").rglob("*.tmpl.md")):
        out, n = render(t)
        print(f"{t.relative_to(PROJ)} -> {out.relative_to(PROJ)} ({n} cited numbers)")


if __name__ == "__main__":
    main()
