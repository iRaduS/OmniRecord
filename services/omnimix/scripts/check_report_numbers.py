#!/usr/bin/env python3
"""Re-read every file-cited number of a Markdown report from the cited file (T11 traceability check).

Citation syntax (used in ``reports/FINAL_REPORT.md`` and the model cards)::

    0.111 [§](../results/eval_bridges_summary.json#metrics.l1.endpoint_lpips.mean)
    0.111 [0.104, 0.118] [§](../results/eval_bridges_summary.json#metrics.l1.endpoint_lpips)

* The number (or ``mean [lo, hi]``) directly precedes a link whose text is ``§``.
* The link path is relative to the Markdown file (falls back to the repo root); ``#`` starts the selector.
* Selector tokens are separated by ``.``; a token in brackets (``[heldout_pairs/ace_lora]``) is taken
  literally (for keys containing ``.`` or ``/``). List indices are integers (negative allowed).
* ``.jsonl``: the first token is ``L<i>`` (0-based line, negative allowed).
* ``.csv``: the first token is ``r<i>`` (0-based data row), the second the column name.
* A selector that resolves to a dict with ``mean`` (and ``ci95``) checks the mean and, if cited, both CI bounds.

A cited number passes if it equals the file value rounded to the cited number of decimals
(tolerance 0.5 units of the last cited digit; integers with thousands separators are exact).

Usage: ``python scripts/check_report_numbers.py [FILE.md ...] [--json OUT]``; exit code 1 on any
mismatch or unresolvable citation.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

PROJ = Path(__file__).resolve().parents[1]
NUM = r"-?\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?"
CITE = re.compile(
    rf"(?<![\w.\-])(?P<num>{NUM})(?:\s*\[\s*(?P<lo>{NUM})\s*,\s*(?P<hi>{NUM})\s*\])?\s*\[§\]\((?P<path>[^)#\s]+)#(?P<sel>[^)\s]+)\)"
)
_cache: dict[Path, Any] = {}


def _rel(p: Path) -> str:
    """Path relative to the repo root when inside it, else absolute."""
    try:
        return str(p.relative_to(PROJ))
    except ValueError:
        return str(p)


def tokens(sel: str) -> list[str]:
    """Split a selector into tokens: ``a.b[c/d].0`` -> ``['a', 'b', 'c/d', '0']``."""
    out, cur, i = [], "", 0
    while i < len(sel):
        c = sel[i]
        if c == "[":
            j = sel.index("]", i)
            if cur:
                out.append(cur)
                cur = ""
            out.append(sel[i + 1:j].strip("'\""))
            i = j + 1
            continue
        if c == ".":
            if cur:
                out.append(cur)
            cur = ""
        else:
            cur += c
        i += 1
    if cur:
        out.append(cur)
    return out


def load(path: Path) -> Any:
    """Load a JSON / JSONL / CSV file (cached)."""
    if path not in _cache:
        if path.suffix == ".jsonl":
            _cache[path] = [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]
        elif path.suffix == ".csv":
            _cache[path] = list(csv.DictReader(open(path, newline="")))
        else:
            _cache[path] = json.loads(path.read_text())
    return _cache[path]


def resolve(path: Path, sel: str) -> Any:
    """Follow the selector through the loaded file."""
    toks = tokens(sel)
    obj = load(path)
    if path.suffix in (".jsonl", ".csv"):
        head = toks.pop(0)
        if not re.fullmatch(r"[Lr]-?\d+", head):
            raise KeyError(f"{path.suffix} selector must start with L<i>/r<i>, got {head!r}")
        obj = obj[int(head[1:])]
    for t in toks:
        if isinstance(obj, list):
            obj = obj[int(t)]
        elif isinstance(obj, dict):
            if t in obj:
                obj = obj[t]
            else:
                raise KeyError(t)
        else:
            raise KeyError(f"cannot index {type(obj).__name__} with {t!r}")
    return obj


def as_float(x: Any) -> float:
    """Convert a file value (number or numeric string) to float."""
    if isinstance(x, bool):
        return float(x)
    return float(x)


def matches(cited: str, value: Any) -> bool:
    """True if ``value`` rounded to the precision of ``cited`` equals ``cited``."""
    v = as_float(value)
    c = float(cited.replace(",", ""))
    if not math.isfinite(v):
        return False
    m = re.fullmatch(r"-?[\d,]*(?:\.(\d+))?(?:[eE]([-+]?\d+))?", cited)
    dec = len(m.group(1) or "") if m else 0
    exp = int(m.group(2)) if m and m.group(2) else 0
    tol = 0.5 * 10 ** (exp - dec) * (1 + 1e-9) + 1e-12
    return abs(v - c) <= tol


def check_file(md: Path) -> tuple[list[dict], int]:
    """Check every citation of one Markdown file; return (records, number of citations)."""
    recs: list[dict] = []
    text = md.read_text()
    n = 0
    for lineno, line in enumerate(text.splitlines(), 1):
        for m in CITE.finditer(line):
            n += 1
            rel = m.group("path")
            p = (md.parent / rel).resolve()
            if not p.exists():
                p = (PROJ / rel.lstrip("./")).resolve()
            rec = {"file": _rel(md), "line": lineno, "cited": m.group(0)[:160],
                   "path": rel, "selector": m.group("sel")}
            try:
                val = resolve(p, m.group("sel"))
                pairs = []
                mkey = next((k for k in ("mean", "mean_diff") if isinstance(val, dict) and k in val), None)
                if mkey:
                    pairs.append((m.group("num"), val[mkey]))
                    if m.group("lo") is not None:
                        pairs += [(m.group("lo"), val["ci95"][0]), (m.group("hi"), val["ci95"][1])]
                elif m.group("lo") is not None and isinstance(val, list) and len(val) == 2:
                    pairs += [(m.group("lo"), val[0]), (m.group("hi"), val[1])]
                else:
                    pairs.append((m.group("num"), val))
                bad = [(c, v) for c, v in pairs if not matches(c, v)]
                rec["status"] = "ok" if not bad else "mismatch"
                if bad:
                    rec["detail"] = [f"cited {c} vs file {v!r}" for c, v in bad]
            except Exception as e:  # noqa: BLE001 - every failure is reported, none is fatal
                rec["status"] = "unresolved"
                rec["detail"] = [f"{type(e).__name__}: {e}"]
            recs.append(rec)
    return recs, n


def main() -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("files", nargs="*", default=["reports/FINAL_REPORT.md"])
    ap.add_argument("--json", default="results/T11/check_report_numbers.json")
    a = ap.parse_args()
    files: list[Path] = []
    for f in a.files:
        p = (PROJ / f) if not Path(f).is_absolute() else Path(f)
        files += sorted(p.glob("*.md")) if p.is_dir() else [p]
    all_recs: list[dict] = []
    per_file = {}
    for md in files:
        recs, n = check_file(md.resolve())
        all_recs += recs
        per_file[_rel(md.resolve())] = {
            "citations": n, "ok": sum(r["status"] == "ok" for r in recs),
            "mismatch": sum(r["status"] == "mismatch" for r in recs),
            "unresolved": sum(r["status"] == "unresolved" for r in recs)}
    bad = [r for r in all_recs if r["status"] != "ok"]
    for r in bad:
        print(f"{r['file']}:{r['line']}: {r['status'].upper()}: {r['path']}#{r['selector']} :: {'; '.join(r['detail'])}")
    summary = {"files": per_file, "citations": len(all_recs), "ok": len(all_recs) - len(bad),
               "failed": len(bad), "passed": not bad and len(all_recs) > 0, "failures": bad}
    out = PROJ / a.json
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=1))
    print(f"checked {len(all_recs)} cited numbers in {len(files)} file(s): {len(all_recs) - len(bad)} ok, {len(bad)} failed")
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
