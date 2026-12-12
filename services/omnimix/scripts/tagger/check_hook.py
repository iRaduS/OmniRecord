#!/usr/bin/env python
"""G4 check (T07): ``omnimix.tagger.tag_clips`` on 4 val clips for the given modes.
Writes results/T07_hook/hook_check_<modes>.json (tags, seconds per clip, validity, device)."""
from __future__ import annotations

import argparse
import json
import sys
import time

import pandas as pd

from omnimix import tagger as T

PROJ = T.PROJ


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", default="siglip,base")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    sel = pd.read_csv(PROJ / "data/v1/tagger/selection.csv")
    paths = [str(PROJ / p) for p in sel[sel.split == "val"].clip_path.iloc[20:24]]
    out = {"clips": [p.replace(str(PROJ) + "/", "") for p in paths], "modes": {}}
    for m in a.modes.split(","):
        t0 = time.time()
        try:
            res = T.tag_clips(paths, mode=m, device=a.device)
            ok = len(res) == len(paths) and all(set(T.FIELDS) <= set(r) for r in res)
            out["modes"][m] = {"ok": ok, "s_per_clip_incl_load": round((time.time() - t0) / len(paths), 3),
                               "tags": [{k: v for k, v in r.items() if k != "_raw"} for r in res]}
        except Exception as e:  # noqa: BLE001 - record the failure
            out["modes"][m] = {"ok": False, "error": f"{type(e).__name__}: {e}"[:500]}
        print(m, out["modes"][m].get("ok"), out["modes"][m].get("s_per_clip_incl_load"), out["modes"][m].get("error"))
    T.unload()
    d = PROJ / "results/T07_hook"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"hook_check_{a.modes.replace(',', '_')}.json").write_text(json.dumps(out, indent=1))
    return 0 if all(v["ok"] for v in out["modes"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
