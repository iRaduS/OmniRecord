"""Copy installed distributions (exact files listed in each dist-info/RECORD) between two
CPython 3.13 site-packages dirs. Used by T01 because PyPI downloads stalled on dgx11; the
source venv is only read. usage: python copy_dists.py SRC_SITE DST_SITE dist1 dist2 ..."""
import csv
import shutil
import sys
from pathlib import Path

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
for name in sys.argv[3:]:
    key = name.lower().replace("-", "_")
    cands = [d for d in src.glob("*.dist-info") if d.name[: -len(".dist-info")].rsplit("-", 1)[0].lower().replace("-", "_") == key]
    if not cands:
        print("MISSING", name)
        continue
    di, n = cands[0], 0
    for row in csv.reader(open(di / "RECORD")):
        rel = row[0]
        if rel.startswith(".."):
            continue
        s, d = src / rel, dst / rel
        if s.is_file():
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(s, d)
            n += 1
    print("copied", di.name, n, "files", flush=True)
