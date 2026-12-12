#!/usr/bin/env python
"""Steps of ``scripts/run_final.sh`` (T10) that need logic: renders, eval reruns, final summary.

- ``render --variants full,...``: ``omnimix render`` per variant with the switches of
  ``results/fallback_matrix.json`` (``omnimix.checkpoints``). Variants (same inputs, seed, length):
  ``full`` (every learned part that resolved), ``rules_planner`` (--planner rules), ``no_adapters``
  (--adapters off), ``no_lora`` (base Wan bridges, adapters off, ACE base; as T09's ``render_demo.sh``),
  ``dsp_audio`` (--audio-bridges dsp). An ablation whose switches equal ``full``'s (its learned part already fell
  back) is not rendered again and is recorded as ``identical_to_full``. A variant is skipped when its
  ``plan_debug.json`` has ``output_check.ok`` and the same switches/length/resolution/seed; a failed or stale
  folder is moved to ``trash/``. One ``timeout`` per variant, bounded by ``--deadline-epoch``.
- ``evals``: rerun T05's ``eval_planner_coupler.py`` if a planner/coupler ``best.pt`` is newer than
  ``results/planner_coupler_eval.csv``; run T07's ``scripts/eval_tagger.sh`` if a tagger checkpoint is newer than
  every ``results/*tagger*eval*`` file. Otherwise reuse the CSVs.
- ``summary``: ``results/final_summary.json`` (or ``--summary``) with every metric and its source path.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJ = Path(os.environ.get("PROJ", "/cluster/vol1/radutv/omni_records"))
sys.path.insert(0, str(PROJ / "src"))
ABLATIONS = ("rules_planner", "no_adapters", "no_lora", "dsp_audio")


def log(msg: str) -> None:
    print(f"{time.strftime('%F %T')} final_steps {msg}", flush=True)


def rel(p: Any) -> str:
    try:
        return str(Path(p).resolve().relative_to(PROJ))
    except ValueError:
        return str(p)


def variant_switches(sw: Dict[str, str], v: str) -> Dict[str, str]:
    """Switches of one variant from the resolved ``full`` switches."""
    s = dict(sw)
    if v == "rules_planner":
        s["--planner"] = "rules"
    elif v == "no_adapters":
        s["--adapters"] = "off"
    elif v == "no_lora":
        s.update({"--video-bridges": "base", "--adapters": "off",
                  "--audio-bridges": "base" if s["--audio-bridges"] != "dsp" else "dsp"})
    elif v == "dsp_audio":
        s["--audio-bridges"] = "dsp"
    return s


def _done(d: Path, want: Dict[str, str]) -> bool:
    pd = d / "plan_debug.json"
    if not (pd.exists() and (d / "aftermovie.mp4").exists()):
        return False
    try:
        dbg = json.loads(pd.read_text())
    except json.JSONDecodeError:
        return False
    args = dbg.get("args", {})
    same = all(str(args.get(k.lstrip("-").replace("-", "_"))) == str(v) for k, v in want.items())
    return bool(dbg.get("output_check", {}).get("ok")) and same


def cmd_render(a: argparse.Namespace) -> int:
    from omnimix.checkpoints import write_matrix
    m = write_matrix(a.matrix)
    full = m["pipeline_switches"]
    status: Dict[str, Any] = {}
    sfile = a.out / "summary.json"
    if sfile.exists():
        status = json.loads(sfile.read_text())
    rc_all = 0
    for v in a.variants.split(","):
        sw = variant_switches(full, v)
        d = a.out / v
        common = {"--minutes": str(a.minutes), "--bridge-res": str(a.res), "--seed": str(a.seed)}
        if v != "full" and sw == full:
            status[v] = {"status": "identical_to_full", "switches": sw,
                         "reason": "the ablated part already fell back in the full render (see fallback matrix)"}
            log(f"{v}: identical to full ({sw}) -> not rendered")
            continue
        fb_sw = status.get(v, {}).get("fallback_switches")
        if _done(d, {**sw, **common}) or (fb_sw and _done(d, {**fb_sw, **common})):
            status.setdefault(v, {})["status"] = "ok"
            status[v]["skipped_rerun"] = True
            log(f"{v}: already rendered (output check ok) -> skip")
            continue
        if d.exists():
            tr = PROJ / "trash" / f"final_{v}_{time.strftime('%Y%m%d_%H%M%S')}"
            tr.parent.mkdir(exist_ok=True)
            shutil.move(str(d), str(tr))
            log(f"{v}: stale/failed folder moved to {rel(tr)}")
        left = a.deadline_epoch - time.time() if a.deadline_epoch else a.variant_timeout_min * 60
        tmo = int(min(a.variant_timeout_min * 60, left))
        if tmo < 300:
            status[v] = {"status": "skipped_deadline", "switches": sw}
            log(f"{v}: {tmo} s left -> skipped")
            rc_all = rc_all or 3
            continue
        cmd = ["omnimix", "render", "--clips", str(a.clips), "--masters", str(a.masters), "--minutes", str(a.minutes),
               "--out", str(d), "--bridge-res", str(a.res), "--gpus", a.gpus, "--seed", str(a.seed),
               "--bridge-steps", str(a.bridge_steps), "--max-gpu-gib", str(a.max_gpu_gib)]
        for k, val in sw.items():
            cmd += [k, val]
        log(f"{v}: {' '.join(cmd)} (timeout {tmo} s)")
        t0 = time.time()
        p = subprocess.run(["timeout", "--kill-after=60", str(tmo)] + cmd, cwd=str(PROJ))
        ok = _done(d, {**sw, **common})
        status[v] = {"status": "ok" if ok else "failed", "rc": p.returncode, "wall_s": round(time.time() - t0, 1),
                     "switches": sw, "dir": rel(d)}
        log(f"{v}: rc={p.returncode} ok={ok} in {time.time() - t0:.0f} s")
        bc = _bridge_count(d)
        if sw.get("--adapters") == "on" and (not ok or bc[1] < bc[0]):
            # L2 path failed (render failed, or bridges replaced by luma fades) -> re-render with adapters off
            fb = dict(sw, **{"--adapters": "off"})
            tr = PROJ / "trash" / f"final_{v}_adapters_failed_{time.strftime('%Y%m%d_%H%M%S')}"
            tr.parent.mkdir(exist_ok=True)
            if d.exists():
                shutil.move(str(d), str(tr))
            left = a.deadline_epoch - time.time() if a.deadline_epoch else a.variant_timeout_min * 60
            tmo = int(min(a.variant_timeout_min * 60, left))
            log(f"{v}: adapters on gave {bc[1]}/{bc[0]} bridges (ok={ok}); kept in {rel(tr)}; "
                f"re-render with --adapters off (timeout {tmo} s)")
            if tmo >= 300:
                cmd2 = [x for x in cmd]
                cmd2[cmd2.index("--adapters") + 1] = "off"
                t0 = time.time()
                p = subprocess.run(["timeout", "--kill-after=60", str(tmo)] + cmd2, cwd=str(PROJ))
                ok = _done(d, {**fb, **common})
                status[v] = {"status": "ok" if ok else "failed", "rc": p.returncode,
                             "wall_s": round(time.time() - t0, 1), "switches": sw, "fallback_switches": fb,
                             "fallback_reason": f"adapters on: {bc[1]}/{bc[0]} bridges generated",
                             "failed_adapters_dir": rel(tr), "dir": rel(d)}
                log(f"{v}: adapters-off rerender rc={p.returncode} ok={ok}")
        rc_all = rc_all or (0 if ok else 2)
        a.out.mkdir(parents=True, exist_ok=True)
        sfile.write_text(json.dumps(status, indent=1))
    a.out.mkdir(parents=True, exist_ok=True)
    sfile.write_text(json.dumps(status, indent=1))
    return rc_all


def _bridge_count(d: Path) -> tuple:
    """(planned generated bridges, generated ok) of a render folder; (0, 0) if unknown."""
    try:
        bc = json.loads((d / "plan_debug.json").read_text()).get("bridge_count", {})
        return int(bc.get("planned_generated", 0)), int(bc.get("generated_ok", 0))
    except Exception:  # noqa: BLE001
        return 0, 0


def _newest_mtime(paths: List[Path]) -> float:
    return max((p.stat().st_mtime for p in paths if p.exists()), default=0.0)


def cmd_evals(a: argparse.Namespace) -> int:
    """Step (e): rerun T05/T07 evaluations only if their checkpoints changed."""
    from omnimix.checkpoints import find_tagger
    out: Dict[str, Any] = {}
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=a.gpus.split(",")[0], CUDA_DEVICE_ORDER="PCI_BUS_ID")
    ck = [PROJ / "runs/planner/best.pt", PROJ / "runs/coupler/best.pt"]
    csv5 = PROJ / "results/planner_coupler_eval.csv"
    if _newest_mtime(ck) > (csv5.stat().st_mtime if csv5.exists() else 0):
        t0 = time.time()
        p = subprocess.run(["timeout", "1800", sys.executable, "scripts/eval_planner_coupler.py"], cwd=str(PROJ),
                           env=env)
        out["t05"] = {"action": "rerun", "rc": p.returncode, "wall_s": round(time.time() - t0, 1), "csv": rel(csv5)}
    else:
        out["t05"] = {"action": "reused", "csv": rel(csv5), "reason": "checkpoints older than the CSV"}
    tg = find_tagger()
    t7 = [Path(x) for x in glob.glob(str(PROJ / "results/*tagger*eval*"))]
    sh = PROJ / "scripts/eval_tagger.sh"
    if tg is None:
        out["t07"] = {"action": "none", "reason": "no tagger checkpoint (fallback SigLIP)",
                      "outputs": [rel(x) for x in t7]}
    elif not sh.exists():
        out["t07"] = {"action": "none", "reason": "no scripts/eval_tagger.sh", "outputs": [rel(x) for x in t7]}
    elif _newest_mtime([tg]) > _newest_mtime(t7):
        t0 = time.time()
        p = subprocess.run(["timeout", "1500", "bash", str(sh)], cwd=str(PROJ), env=env)
        out["t07"] = {"action": "rerun", "rc": p.returncode, "wall_s": round(time.time() - t0, 1),
                      "outputs": [rel(x) for x in glob.glob(str(PROJ / "results/*tagger*eval*"))]}
    else:
        out["t07"] = {"action": "reused", "outputs": [rel(x) for x in t7], "reason": "checkpoint older than outputs"}
    a.status.parent.mkdir(parents=True, exist_ok=True)
    a.status.write_text(json.dumps(out, indent=1))
    log(f"evals: {out}")
    return 0


# ---------------------------------------------------------------------------------------------- summary
def _beat_hit(edl: Dict[str, Any], tol: float = 0.070) -> Optional[float]:
    """Share of cut times within ``tol`` s of an EDL beat."""
    import numpy as np
    beats = np.asarray(edl.get("beats", {}).get("time_s", []), float)
    ts = []
    for c in edl.get("cuts", []):
        for k in ("time_s", "t_s", "at_s", "t"):
            if isinstance(c, dict) and k in c:
                ts.append(float(c[k]))
                break
    if not len(beats) or not ts:
        return None
    return float(np.mean([np.min(np.abs(beats - t)) <= tol for t in ts]))


def render_block(d: Path) -> Dict[str, Any]:
    pdj = d / "plan_debug.json"
    if not pdj.exists():
        return {"present": False, "dir": rel(d)}
    dbg = json.loads(pdj.read_text())
    edl = json.loads((d / "edl.json").read_text()) if (d / "edl.json").exists() else {}
    tim = json.loads((d / "timing.json").read_text()) if (d / "timing.json").exists() else {}
    br = dbg.get("bridges", {})
    p0 = [v.get("psnr_first_db") for v in br.values() if v.get("psnr_first_db") is not None]
    p1 = [v.get("psnr_last_db") for v in br.values() if v.get("psnr_last_db") is not None]
    sec = [v.get("seconds") for v in br.values() if v.get("seconds") is not None]
    return {"present": True, "dir": rel(d), "source": rel(pdj),
            "output_check": dbg.get("output_check"), "planned_duration_s": dbg.get("planned_duration_s"),
            "fallback_matrix_used": {k: (v.get("used") if isinstance(v, dict) else v)
                                     for k, v in dbg.get("fallback_matrix", {}).items()
                                     if k in ("planner", "video_bridges", "adapters", "audio_bridges", "tagger")},
            "bridge_count": dbg.get("bridge_count"), "video_techniques": dbg.get("techniques", {}).get("video"),
            "audio_techniques": [t.get("technique") for t in dbg.get("techniques", {}).get("audio", [])],
            "n_shots": len(edl.get("shots", [])), "cut_beat_hit_70ms": _beat_hit(edl),
            "bridge_psnr_first_db_mean": sum(p0) / len(p0) if p0 else None,
            "bridge_psnr_last_db_mean": sum(p1) / len(p1) if p1 else None,
            "bridge_seconds_mean": sum(sec) / len(sec) if sec else None,
            "loudness": dbg.get("audio_render", {}).get("loudness"), "timing_s": tim,
            "n_warnings": len(dbg.get("warnings", []))}


def cmd_summary(a: argparse.Namespace) -> int:
    out: Dict[str, Any] = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "tiny": bool(a.tiny)}
    mpath = a.matrix
    out["fallback_matrix"] = {"source": rel(mpath), **(json.loads(mpath.read_text()) if mpath.exists() else {})}
    rs = a.out / "summary.json"
    rstat = json.loads(rs.read_text()) if rs.exists() else {}
    out["renders"] = {"status_source": rel(rs), "status": rstat}
    for v in ("full",) + ABLATIONS:
        out["renders"][v] = render_block(a.out / v)
    full_used = out["renders"]["full"].get("fallback_matrix_used")
    if full_used and "pipeline_switches" in out["fallback_matrix"]:
        sw = out["fallback_matrix"]["pipeline_switches"]
        out["renders"]["full_matches_matrix"] = {
            "planner": full_used.get("planner") == sw["--planner"],
            "video_bridges": full_used.get("video_bridges") == sw["--video-bridges"],
            "adapters": full_used.get("adapters") == sw["--adapters"],
            "audio_bridges": full_used.get("audio_bridges") == sw["--audio-bridges"],
            "tagger": full_used.get("tagger") == sw["--tagger"]}
    for key, path in (("eval_bridges", a.bridges_summary), ("eval_audio", a.audio_summary)):
        if path.exists():
            s = json.loads(path.read_text())
            out[key] = {"source": rel(path), "csv": s.get("csv"), "metrics": s.get("metrics") or s.get("groups"),
                        "paired": s.get("paired") or s.get("paired_heldout"), "expectations": s.get("expectations"),
                        "variants": s.get("variants"), "t06_r3": s.get("t06_r3")}
        else:
            out[key] = {"source": rel(path), "present": False}
    csv5 = PROJ / "results/planner_coupler_eval.csv"
    out["planner_coupler"] = {"source": rel(csv5),
                              "rows": list(csv.DictReader(open(csv5))) if csv5.exists() else None}
    t7 = sorted(glob.glob(str(PROJ / "results/*tagger*eval*.csv")) + glob.glob(str(PROJ / "results/T07*/metrics.json")))
    out["tagger"] = {"sources": [rel(x) for x in t7]}
    for x in t7:
        if x.endswith(".json"):
            out["tagger"][rel(x)] = json.loads(Path(x).read_text())
        else:
            out["tagger"][rel(x)] = list(csv.DictReader(open(x)))[:200]
    ace = PROJ / "results/T06_ace_eval/metrics.json"
    out["ace_lora_r3"] = {"source": rel(ace), **(json.loads(ace.read_text()) if ace.exists() else {"present": False})}
    st = a.status_dir
    steps = {}
    for f in sorted(st.glob("final*_status.jsonl")) if st.exists() else []:
        for line in f.read_text().splitlines():
            try:
                r = json.loads(line)
                steps[r["step"]] = r
            except (json.JSONDecodeError, KeyError):
                pass
    out["steps"] = steps
    ev = a.evals_status
    out["evals_step"] = json.loads(ev.read_text()) if ev.exists() else None
    a.summary.parent.mkdir(parents=True, exist_ok=True)
    a.summary.write_text(json.dumps(out, indent=1, default=str))
    log(f"summary -> {rel(a.summary)}")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("render", "evals", "summary"))
    ap.add_argument("--variants", default="full")
    ap.add_argument("--out", type=Path, default=PROJ / "renders/final")
    ap.add_argument("--clips", type=Path, default=PROJ / "data/demo/clips")
    ap.add_argument("--masters", type=Path, default=PROJ / "data/demo/masters")
    ap.add_argument("--minutes", type=float, default=2.5)
    ap.add_argument("--res", type=int, default=704)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bridge-steps", type=int, default=30)
    ap.add_argument("--gpus", default=os.environ.get("OMX_GPUS", "0,1,2,3,4,5,6,7"))
    ap.add_argument("--max-gpu-gib", type=float, default=0.0)
    ap.add_argument("--variant-timeout-min", type=float, default=60)
    ap.add_argument("--deadline-epoch", type=float, default=0.0)
    ap.add_argument("--matrix", type=Path, default=PROJ / "results/fallback_matrix.json")
    ap.add_argument("--summary", type=Path, default=PROJ / "results/final_summary.json")
    ap.add_argument("--bridges-summary", type=Path, default=PROJ / "results/eval_bridges_summary.json")
    ap.add_argument("--audio-summary", type=Path, default=PROJ / "results/eval_audio_summary.json")
    ap.add_argument("--status-dir", type=Path, default=PROJ / "logs")
    ap.add_argument("--evals-status", type=Path, default=PROJ / "results/final_evals_step.json")
    ap.add_argument("--status", type=Path, default=PROJ / "results/final_evals_step.json")
    ap.add_argument("--tiny", action="store_true")
    a = ap.parse_args(argv)
    return {"render": cmd_render, "evals": cmd_evals, "summary": cmd_summary}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
