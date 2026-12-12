"""pytest glue for script-style checks (T01).

``tests/test_core.py`` is a plain script: it records each check in a module-level dict
``RESULTS`` via ``check(name, cond)`` and has no ``test_*`` functions, so plain pytest would
collect nothing (exit code 5) and never fail. This hook runs such a script once per session
and turns every recorded check into its own pytest item, so ``pytest -q tests/test_core.py``
reports one pass/fail per check. The script itself is left untouched.
"""
from __future__ import annotations

import runpy
from pathlib import Path
from typing import Dict, Iterator

import pytest

SCRIPT_CHECK_FILES = {"test_core.py"}


class ScriptCheckItem(pytest.Item):
    """One recorded ``check(name, cond)`` of a script-style test file."""

    def __init__(self, *, passed: bool, **kwargs) -> None:
        super().__init__(**kwargs)
        self.passed = passed

    def runtest(self) -> None:
        assert self.passed, f"check failed: {self.name}"

    def reportinfo(self):
        return self.path, None, f"check: {self.name}"


class ScriptChecks(pytest.File):
    """Run the script once and expose its ``RESULTS`` dict as items."""

    def collect(self) -> Iterator[ScriptCheckItem]:
        ns = runpy.run_path(str(self.path), run_name=f"script_checks_{self.path.stem}")
        results: Dict[str, bool] = ns.get("RESULTS", {})
        if not results:
            raise pytest.UsageError(f"{self.path} recorded no checks in RESULTS")
        for name, passed in results.items():
            yield ScriptCheckItem.from_parent(self, name=name, passed=bool(passed))


def pytest_pycollect_makemodule(module_path: Path, parent):  # noqa: ANN001
    """Replace the default Module collector for script-style check files."""
    if Path(module_path).name in SCRIPT_CHECK_FILES:
        return ScriptChecks.from_parent(parent, path=Path(module_path))
    return None
