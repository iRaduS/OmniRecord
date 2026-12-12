"""T02 data checks: manifest fields (D1), demo-test disjointness (D4), fetcher helpers.

The checks on the real manifests are skipped when ``data/manifests/*.csv`` are absent
(``data/`` is git-ignored, so a fresh clone may not have them). Stdlib + pytest only.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, rel: str):
    """Import a script under ``scripts/data`` as a module."""
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


cm = _load("t02_check_manifests", "scripts/data/check_manifests.py")
fs = _load("t02_fetch_set", "scripts/data/fetch_set.py")


def _row(i: str, split: str, url: str, **kw: str) -> dict[str, str]:
    base = dict(id=i, url=url, licence="CC BY 4.0", tier="T0", split=split, fetch_method="http",
                fetch_url=url)
    base.update(kw)
    return base


def test_disjoint_detects_overlap() -> None:
    rows = {"v1e": [_row("yt_a", "train", "https://www.youtube.com/watch?v=AAAAAAAAAAA")],
            "demo": [_row("x", "demo_test", "https://youtu.be/AAAAAAAAAAA")]}
    errs, _ = cm.check_disjoint(rows)
    assert errs, "same YouTube id in demo_test and train must be flagged"


def test_disjoint_artist_title_and_train_val() -> None:
    rows = {"a1": [_row("a", "demo_test", "https://archive.org/details/x", artist="DJ Ä", title="Track 1"),
                   _row("b", "train", "https://archive.org/details/y", artist="dj a", title="track-1"),
                   _row("c", "val", "https://archive.org/details/y")]}
    errs, _ = cm.check_disjoint(rows)
    assert any("demo_test" in e for e in errs)
    assert any("train" in e and "val" in e and "share" in e for e in errs)


def test_tar_members_sharing_a_tar_are_distinct() -> None:
    tar = "https://cdn.freesound.org/mtg-jamendo/raw_30s/audio/raw_30s_audio-17.tar"
    rows = {"a1": [_row("m1", "train", "https://www.jamendo.com/track/1", fetch_method="tar_member",
                        fetch_url=tar, tar_offset="512", tar_size="10"),
                   _row("m2", "val", "https://www.jamendo.com/track/2", fetch_method="tar_member",
                        fetch_url=tar, tar_offset="2048", tar_size="10")]}
    errs, _ = cm.check_disjoint(rows)
    assert not errs, errs


def test_fields_check() -> None:
    good = _row("ok_1", "train", "https://a.b/c")
    bad = _row("bad id", "dev", "https://a.b/d", tier="TX")
    assert not cm.check_fields("s", [good])
    assert len(cm.check_fields("s", [bad])) >= 3


def test_rate_cap_follows_downloads_log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    log = tmp_path / "downloads.log"
    log.write_text("[x] progress 1G\n")
    monkeypatch.setattr(fs, "DOWNLOADS_LOG", log)
    assert fs.rate_cap(4_000_000, 4, 0) == 1_000_000  # 4 MB/s total over 4 workers
    log.write_text("[x] progress 1G\n[y] ALL DONE\n")
    assert fs.rate_cap(4_000_000, 4, 0) == 0  # uncapped after ALL DONE


def test_pick_test_rows_round_robin() -> None:
    rows = [dict(id=f"h{i}", fetch_method="http", est_bytes=str(100 + i)) for i in range(5)]
    rows += [dict(id=f"t{i}", fetch_method="tar_member", est_bytes=str(50 + i)) for i in range(5)]
    rows.append(dict(id="huge", fetch_method="http", est_bytes=str(10**12)))
    got = fs.pick_test_rows(rows, 4, 10**9)
    assert [r["id"] for r in got] == ["h0", "t0", "h1", "t1"]


def test_find_output_ignores_partials(tmp_path: Path) -> None:
    (tmp_path / "x.f136.mp4").write_bytes(b"0")
    (tmp_path / "x.mp4.part").write_bytes(b"0")
    assert fs.find_output(tmp_path, "x") is None
    (tmp_path / "x.mp4").write_bytes(b"0")
    assert fs.find_output(tmp_path, "x") == tmp_path / "x.mp4"


@pytest.mark.skipif(not all((cm.MANIFESTS / f).exists() for f in cm.SETS.values()),
                    reason="T02 manifests not present")
def test_real_manifests_d1_d4() -> None:
    rows = {s: cm.load(cm.MANIFESTS / f) for s, f in cm.SETS.items()}
    errs = [e for s, r in rows.items() for e in cm.check_fields(s, r)]
    assert not errs, errs[:10]
    d4, _ = cm.check_disjoint(rows)
    assert not d4, d4[:10]
    assert sum(r["split"] == "demo_test" for r in rows["a1"]) >= 5
    assert all(r["split"] == "demo_test" for r in rows["demo"])
