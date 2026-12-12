"""Tests for scripts/check_report_numbers.py (T11 traceability check)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "check_report_numbers", Path(__file__).resolve().parents[1] / "scripts" / "check_report_numbers.py")
crn = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(crn)


def test_tokens_brackets_and_dots() -> None:
    """Bracketed tokens are literal; dots separate."""
    assert crn.tokens("groups[heldout_pairs/dsp].lufs_dip.ci95.0") == ["groups", "heldout_pairs/dsp", "lufs_dip", "ci95", "0"]


def test_matches_rounding() -> None:
    """A cited value passes iff it is the file value rounded to the cited decimals."""
    assert crn.matches("0.111", 0.11084466)
    assert not crn.matches("0.112", 0.11084466)
    assert crn.matches("3,180", 3180)
    assert crn.matches("3.2e-05", 3.197e-05)
    assert not crn.matches("1.0", float("nan"))


def test_check_file_detects_mismatch(tmp_path: Path) -> None:
    """Correct, wrong, CI-form and unresolvable citations are classified correctly."""
    (tmp_path / "r.json").write_text(json.dumps({"m": {"mean": 0.5, "ci95": [0.4, 0.6]}, "x": [1.25]}))
    (tmp_path / "r.csv").write_text("metric,val\na,0.75\n")
    md = tmp_path / "rep.md"
    md.write_text("ok 0.50 [0.40, 0.60] [§](r.json#m) and 1.3 [§](r.json#x.0)\n"
                  "bad 0.9 [§](r.csv#r0.val) missing 1 [§](r.json#nope)\n")
    recs, n = crn.check_file(md)
    assert n == 4
    assert [r["status"] for r in recs] == ["ok", "ok", "mismatch", "unresolved"]
