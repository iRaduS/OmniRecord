#!/usr/bin/env python
"""T01 acceptance E1: import checks for the main venv.

Imports torch (CUDA on the granted GPU), VideoX-Fun's Wan2.2 model/pipeline/utils modules,
ACE-Step-1.5's inference/handler modules (from source via PYTHONPATH) and ``omnimix.core``,
recording version, wall time (s) and the error for each. Writes
``results/T01_imports/{config,metrics,provenance}.json``; exit 0 iff all imports succeed.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Dict, List

PROJ = Path(os.environ.get("PROJ", Path(__file__).resolve().parents[1]))
TP = PROJ / "src" / "third_party"
for p in (TP / "VideoX-Fun", TP / "ACE-Step-1.5"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

MODULES = [
    "torch", "torchvision", "torchaudio", "diffusers", "transformers", "accelerate", "peft",
    # VideoX-Fun (Wan2.2-Fun inference + training imports)
    "videox_fun.models", "videox_fun.pipeline", "videox_fun.utils", "videox_fun.data",
    "videox_fun.data.dataset_image_video",
    # ACE-Step-1.5 (inference / handler)
    "acestep.inference", "acestep.handler",
    # OmniMix
    "omnimix.core", "omnimix.patches.videox_t5_cache",
    # analysis / data stack
    "librosa", "soundfile", "pyloudnorm", "cv2", "scenedetect", "pandas", "pyarrow", "scipy", "skimage",
    "lpips", "yt_dlp", "beat_this", "demucs", "decord", "av",
]
REQUIRED = {"torch", "torchvision", "torchaudio", "diffusers", "transformers", "accelerate", "peft",
            "videox_fun.models", "videox_fun.pipeline", "videox_fun.utils", "acestep.inference", "omnimix.core"}


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=PROJ / "results" / "T01_imports")
    args = ap.parse_args(argv)
    os.environ.setdefault("VIDEOX_ATTENTION_TYPE", "SDPA")
    res: Dict[str, Dict[str, object]] = {}
    for name in MODULES:
        t0 = time.time()
        try:
            mod = importlib.import_module(name)
            res[name] = {"ok": True, "version": str(getattr(mod, "__version__", "")), "seconds": round(time.time() - t0, 2)}
        except BaseException as e:  # noqa: BLE001 - record everything
            res[name] = {"ok": False, "error": f"{type(e).__name__}: {e}"[:400],
                         "trace_tail": traceback.format_exc()[-800:], "seconds": round(time.time() - t0, 2)}
    import torch
    cuda = {"available": torch.cuda.is_available(), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "torch_cuda": torch.version.cuda}
    if cuda["available"]:
        cuda.update(name=torch.cuda.get_device_name(0), capability=list(torch.cuda.get_device_capability(0)),
                    arch_list=torch.cuda.get_arch_list())
        x = torch.ones(2, device="cuda", dtype=torch.float16)
        cuda["fp16_tensor_on_gpu"] = bool((x + x).sum().item() == 4.0)
    if res.get("videox_fun.models", {}).get("ok"):
        import videox_fun.models as vm
        import videox_fun.pipeline as vp
        res["videox_fun.models"]["has_Wan2_2Transformer3DModel"] = hasattr(vm, "Wan2_2Transformer3DModel")
        res["videox_fun.models"]["has_AutoencoderKLWan3_8"] = hasattr(vm, "AutoencoderKLWan3_8")
        res["videox_fun.pipeline"]["has_Wan2_2FunInpaintPipeline"] = hasattr(vp, "Wan2_2FunInpaintPipeline")
    if res.get("acestep.inference", {}).get("ok"):
        import acestep.inference as ai
        res["acestep.inference"]["has_generate_music"] = hasattr(ai, "generate_music")
    req_ok = all(res[m]["ok"] for m in REQUIRED) and cuda["available"]
    metrics = {"cuda": cuda, "imports": res, "required": sorted(REQUIRED), "required_ok": req_ok,
               "optional_failed": sorted(m for m in MODULES if m not in REQUIRED and not res[m]["ok"])}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "config.json").write_text(json.dumps({"modules": MODULES, "required": sorted(REQUIRED)}, indent=2))
    (args.out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (args.out_dir / "provenance.json").write_text(json.dumps(
        {"script": "scripts/t01_import_check.py", "python": sys.version.split()[0], "executable": sys.executable,
         "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, indent=2))
    for m in MODULES:
        r = res[m]
        print(f"{'OK  ' if r['ok'] else 'FAIL'} {m:40s} {r.get('version', '')} {r.get('error', '')}")
    print(json.dumps(cuda))
    print("REQUIRED_OK" if req_ok else "REQUIRED_FAILED")
    return 0 if req_ok else 1


if __name__ == "__main__":
    sys.exit(main())
