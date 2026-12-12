"""T14: 12 evenly spaced frames of a render as a 4 x 3 grid, each labelled with time and the EDL clip on screen.

usage: python scripts/t14_overview.py --render renders/preview_full_t14 --out results/T14_overview.png
"""
from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--render", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=12)
    a = ap.parse_args()
    rd = Path(a.render)
    edl = json.loads((rd / "edl.json").read_text())
    dur = float(edl["duration_s"])
    tiles = []
    with tempfile.TemporaryDirectory(dir=Path("tmp").resolve() if Path("tmp").exists() else None) as td:
        for k in range(a.n):
            t = (k + 0.5) * dur / a.n
            f = Path(td) / f"{k:02d}.png"
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t:.3f}", "-i", str(rd / "aftermovie.mp4"),
                            "-frames:v", "1", "-vf", "scale=480:-2", str(f)], check=True, timeout=120)
            sh = next((s for s in edl["shots"] if s["t_in_s"] <= t < s["t_out_s"]), edl["shots"][-1])
            im = Image.open(f).convert("RGB")
            d = ImageDraw.Draw(im)
            label = f"{t:6.1f}s  {Path(sh['path']).stem}"
            d.rectangle([0, 0, im.width, 18], fill=(0, 0, 0))
            d.text((4, 3), label, fill=(255, 255, 255))
            tiles.append(im)
    w, h = tiles[0].size
    cols = 4
    rows = (len(tiles) + cols - 1) // cols
    grid = Image.new("RGB", (cols * w, rows * h))
    for k, im in enumerate(tiles):
        grid.paste(im.resize((w, h)), ((k % cols) * w, (k // cols) * h))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    grid.save(a.out, dpi=(150, 150))
    print(json.dumps({"out": a.out, "frames": len(tiles), "size": grid.size}))


if __name__ == "__main__":
    main()
