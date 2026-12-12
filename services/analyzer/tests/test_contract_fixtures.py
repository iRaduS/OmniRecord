from pathlib import Path

import pytest

from tests.contract_fixtures import FIXTURES, fixtures, render


@pytest.mark.skipif(not FIXTURES.exists(), reason="packages/contracts is not next to this service")
def test_contract_fixtures_are_current(tmp_path: Path):
    """The TS tests parse these files; refresh with `uv run python -m tests.contract_fixtures`."""
    expected = {f"{name}.json": render(data) for name, data in fixtures(tmp_path).items()}
    actual = {p.name: p.read_text() for p in FIXTURES.glob("*.json")}
    assert actual == expected
