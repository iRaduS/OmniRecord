#!/usr/bin/env python
"""``omnimix render`` with an explicit L2 adapter checkpoint (task T08 test helper).

The pipeline picks the newest ``runs/L2/checkpoint-*``; this wrapper points it at ``--l2-ckpt`` instead (e.g. a
dry-run checkpoint) without touching ``runs/L2``. All other arguments go to ``omnimix render`` unchanged.

Usage: python scripts/l2/render_with_l2.py --l2-ckpt runs/L2_dryrun/checkpoint-26 -- render --clips ... --adapters on
"""
import sys
from pathlib import Path

PROJ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJ / "src"))


def main() -> int:
    argv = sys.argv[1:]
    assert argv[0] == "--l2-ckpt", __doc__
    ck = Path(argv[1]).resolve()
    rest = argv[3:] if len(argv) > 2 and argv[2] == "--" else argv[2:]
    import omnimix.pipeline.bridges as vb
    vb.l2_checkpoint = lambda: ck
    from omnimix.pipeline.cli import main as cli_main
    return cli_main(rest)


if __name__ == "__main__":
    sys.exit(main())
