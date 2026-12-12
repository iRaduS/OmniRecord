"""Clip-tagger hook of the analysis stage (T10): ``--tagger {lora,base,siglip}``.

``siglip`` (the fallback) keeps the SigLIP 2 zero-shot tags that ``analysis.analyze_shots`` already wrote.
``lora`` / ``base`` call T07's ``omnimix.tagger.tag_clips(paths, <mode>)`` once per clip (on the 1280x704 proxy)
and apply the returned JSON to every candidate segment of that clip:

- ``scene`` / ``camera`` / ``tod`` (or ``time_of_day``) values that are keys of the ``omnimix.captions``
  vocabulary replace the SigLIP tags (and ``shot_type`` / ``source_type`` are recomputed as in ``analysis``);
  values outside the vocabulary are ignored, so bridge prompts keep using cached umT5 captions;
- the whole tag dict is stored as ``row["vlm_tags"]`` (JSON string) and ``row["tagger"]`` = mode used.

Any failure (no ``tagger.py``, no LoRA checkpoint for ``lora``, exception, invalid output) falls back to
``siglip`` with a logged warning. Tags are cached per (proxy file, size, mode, checkpoint) in
``cache/pipeline/tags``.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from omnimix.pipeline.common import CACHE, RunLog, atomic_replace

MODE_KW = ("mode", "backend", "tagger", "kind", "switch", "source", "method", "variant")


def resolve_tagger(requested: str, log: RunLog) -> Tuple[str, Any]:
    """Requested mode -> (mode used, checkpoint path or None). Missing parts -> ``siglip`` + warning."""
    if requested == "siglip":
        return "siglip", None
    from omnimix.checkpoints import PROJ, find_tagger
    if not (PROJ / "src" / "omnimix" / "tagger.py").exists():
        log.warn(f"tagger: --tagger {requested} but no src/omnimix/tagger.py (T07 hook) -> siglip")
        return "siglip", None
    if requested == "lora":
        ck = find_tagger()
        if ck is None:
            log.warn("tagger: no tagger LoRA checkpoint in runs/tagger -> siglip")
            return "siglip", None
        return "lora", ck
    return "base", None


def _call_tag_clips(paths: List[str], mode: str) -> List[Dict[str, Any]]:
    """Call ``omnimix.tagger.tag_clips`` with the mode switch under whatever keyword it uses."""
    from omnimix import tagger
    fn = tagger.tag_clips
    params = inspect.signature(fn).parameters
    kw = next((k for k in MODE_KW if k in params), None)
    out = fn(paths, **{kw: mode}) if kw else (fn(paths, mode) if len(params) > 1 else fn(paths))
    out = list(out)
    if len(out) != len(paths):
        raise ValueError(f"tag_clips returned {len(out)} results for {len(paths)} clips")
    for fname in ("unload", "free", "release", "close"):
        f = getattr(tagger, fname, None)
        if callable(f) and not inspect.signature(f).parameters:
            try:
                f()
            except Exception:  # noqa: BLE001
                pass
            break
    return [o if isinstance(o, dict) else {} for o in out]


def apply_tags(rows: List[Dict[str, Any]], clips: Sequence[Any], requested: str, log: RunLog) -> Dict[str, Any]:
    """Tag clips with the chosen tagger and update the shot rows in place. Returns debug info."""
    mode, ck = resolve_tagger(requested, log)
    info: Dict[str, Any] = {"requested": requested, "used": mode, "ckpt": str(ck) if ck else None}
    if mode == "siglip":
        for r in rows:
            r["tagger"] = "siglip"
        return info
    from omnimix.captions import CAMERAS, SCENES, TIMES
    from omnimix.pipeline.analysis import SCENE_TO_SHOT
    cdir = CACHE / "tags"
    cdir.mkdir(parents=True, exist_ok=True)
    tags: Dict[str, Dict[str, Any]] = {}
    todo: List[Tuple[str, str, Path]] = []
    for c in clips:
        st = os.stat(c.proxy)
        key = hashlib.md5(f"{c.proxy}|{st.st_size}|{mode}|{ck}".encode()).hexdigest()[:16]
        f = cdir / f"{c.id}_{key}.json"
        if f.exists():
            tags[c.id] = json.loads(f.read_text())
        else:
            todo.append((c.id, c.proxy, f))
    try:
        if todo:
            res = _call_tag_clips([p for _, p, _ in todo], mode)
            for (cid, _, f), t in zip(todo, res):
                tags[cid] = t
                tmp = f.with_suffix(f".tmp{os.getpid()}")
                tmp.write_text(json.dumps(t))
                atomic_replace(tmp, f)
    except Exception as e:  # noqa: BLE001
        log.warn(f"tagger {mode} failed ({type(e).__name__}: {e}) -> siglip"[:300])
        for r in rows:
            r["tagger"] = "siglip"
        info.update(used="siglip", error=f"{type(e).__name__}: {e}"[:300])
        return info
    finally:
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass
    n_changed = 0
    for r in rows:
        t = tags.get(r["clip"], {})
        r["tagger"] = mode
        r["vlm_tags"] = json.dumps(t)
        old = (r.get("scene"), r.get("tod"), r.get("camera"))
        sc, cam = t.get("scene"), t.get("camera") or t.get("camera_type")
        tod = t.get("tod") or t.get("time_of_day")
        if isinstance(sc, str) and sc in SCENES:
            r["scene"] = sc
        if isinstance(cam, str) and cam in CAMERAS:
            r["camera"] = cam
        if isinstance(tod, str) and tod in TIMES:
            r["tod"] = tod
        if "scene" in r:
            r["shot_type"] = SCENE_TO_SHOT.get(r["scene"], 7)
            if not r.get("anchored"):
                r["source_type"] = 1 if r["scene"] == "drone_aerial" or r.get("camera") == "drone" else 3
        n_changed += old != (r.get("scene"), r.get("tod"), r.get("camera"))
    info.update(n_clips=len(clips), n_tagged=len(tags), n_new=len(todo), n_rows_changed=n_changed)
    log.info(f"tagger {mode}: {len(tags)} clips tagged ({len(todo)} new), {n_changed} segments re-tagged")
    return info
