"""Verify installed files of the given distributions against the sha256 in their dist-info/RECORD
(the hashes come from the original wheels). usage: python verify_records.py SITE dist1 dist2 ...
Prints one line per dist: name, files checked, mismatches, missing; exit 1 if any mismatch/missing."""
import base64, csv, hashlib, sys
from pathlib import Path

site = Path(sys.argv[1]); bad_total = 0
for name in sys.argv[2:]:
    key = name.lower().replace("-", "_")
    cands = [d for d in site.glob("*.dist-info") if d.name[:-len(".dist-info")].rsplit("-", 1)[0].lower().replace("-", "_") == key]
    if not cands:
        print("NOTFOUND", name); bad_total += 1; continue
    di = cands[0]; n = mism = miss = 0
    for row in csv.reader(open(di / "RECORD")):
        if len(row) < 2 or not row[1] or row[0].startswith(".."):
            continue
        algo, _, want = row[1].partition("=")
        p = site / row[0]
        if not p.is_file():
            miss += 1; continue
        got = base64.urlsafe_b64encode(hashlib.new(algo, p.read_bytes()).digest()).rstrip(b"=").decode()
        n += 1; mism += got != want
    bad_total += mism + miss
    print(f"{di.name:45s} checked={n} mismatched={mism} missing={miss}")
sys.exit(1 if bad_total else 0)
