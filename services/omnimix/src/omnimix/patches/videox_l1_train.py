"""OmniMix L1 wrapper around VideoX-Fun's ``scripts/wan2.2_fun/train_lora.py`` (task T03).

Runs the unmodified third-party script with ``runpy`` after installing these runtime patches
(nothing under ``src/third_party`` is edited):

1. **fp32 LoRA master weights** (from :mod:`omnimix.patches.videox_train_lora_fp16`): PEFT casts
   injected LoRA weights to fp16, which breaks the fp16 GradScaler.
2. **Cached umT5 embeddings** (env ``OMX_T5_CACHE``): ``WanT5EncoderModel.from_pretrained`` returns
   :class:`CachedT5Encoder`, a parameter-free module that maps the (unpadded) token ids of a caption
   to its fp32 embedding precomputed by ``scripts/v1/text_emb.py`` with the pipeline's own
   ``_get_t5_prompt_embeds``. The training loop (train_lora.py ~L1684-1698) still tokenises with
   ``padding="max_length"`` and trims to ``seq_lens``, so it gets exactly the cached rows. The 11 GB
   encoder is never loaded. Unknown captions raise ``KeyError`` (no silent fallback).
3. **Bridge-biased inpaint masks** (env ``OMX_BRIDGE_P``, default 0.65): with that probability
   ``get_random_mask`` returns a mask keeping exactly the first and last frames (1 = generate,
   0 = known, shape ``(f, 1, h, w)`` uint8 like upstream); otherwise the original sampler runs.
   Every call appends ``{"src", "f", "first_last_exact"}`` to ``$OMX_LOG_DIR/mask_stats/pid<pid>.jsonl``;
   ``first_last_exact`` is computed from the returned mask itself.
4. **Step log + VAE timing + wall-clock guard**: ``Accelerator.log`` (called once per optimisation
   step on every rank, train_lora.py ~L1809) is wrapped to append to
   ``$OMX_LOG_DIR/steps_rank<r>.jsonl``: step, loss, step seconds, seconds inside ``vae.encode``
   (timed with ``cuda.synchronize``), VAE share, ``max_memory_allocated``/``reserved`` (GiB). When
   ``time.time() > OMX_DEADLINE_EPOCH`` on any rank (all-reduced, so all ranks agree on the step) or
   the step reaches ``OMX_STOP_AT_STEP``, every rank calls ``accelerator.save_state`` into
   ``checkpoint-<step>`` (same collective call as upstream's DDP ``--save_state`` branch) and exits 0.
   50 consecutive non-finite losses abort with exit code 3.
5. **Resume fix**: upstream's save hook pops the model weights (only the LoRA safetensors is written),
   but its load hook does not pop the model, so ``accelerator.load_state`` looks for
   ``pytorch_model.bin`` and fails. The wrapped load hook loads
   ``lora_diffusion_pytorch_model.safetensors`` into the LoRA parameters (all keys must match) and
   pops the model so accelerate restores only optimizer/scheduler/scaler/RNG state.

Usage (script given to ``accelerate launch``)::

    accelerate launch ... src/omnimix/patches/videox_l1_train.py <VideoX-Fun>/scripts/wan2.2_fun/train_lora.py <args>
"""
from __future__ import annotations

import json
import math
import os
import runpy
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

from omnimix.patches.videox_train_lora_fp16 import install as install_fp32_lora

LORA_FILE = "lora_diffusion_pytorch_model.safetensors"


def _log_dir() -> str:
    d = os.environ.get("OMX_LOG_DIR", "")
    if d:
        os.makedirs(d, exist_ok=True)
    return d


# --------------------------------------------------------------------------------------------- 2. T5
class CachedT5Encoder(nn.Module):
    """Parameter-free stand-in for ``WanT5EncoderModel`` that returns cached fp32 umT5 embeddings.

    ``forward(input_ids [B, 512], attention_mask [B, 512])`` returns ``(emb [B, 512, 4096],)`` with the
    cached embedding in the first ``seq_len`` rows and zeros elsewhere (the caller trims to ``seq_len``).
    """

    def __init__(self, cache_path: str) -> None:
        super().__init__()
        blob = torch.load(cache_path, map_location="cpu", weights_only=False)
        self.table: Dict[Tuple[int, ...], torch.Tensor] = {}
        for cap, ent in blob["entries"].items():
            ids = tuple(int(i) for i in ent["input_ids"])
            emb = ent["emb"].float()
            if emb.shape[0] != len(ids):
                raise ValueError(f"cache entry length mismatch for {cap[:60]!r}: {emb.shape[0]} vs {len(ids)}")
            self.table[ids] = emb
        self.dim = next(iter(self.table.values())).shape[1]
        self.register_buffer("_probe", torch.zeros(1), persistent=False)
        self.hits = 0
        print(f"[omnimix.videox_l1_train] umT5 cache: {len(self.table)} captions from {cache_path}", flush=True)

    @property
    def dtype(self) -> torch.dtype:  # noqa: D401
        return self._probe.dtype

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, **_: Any):
        """Look up each row's unpadded token ids; see class docstring."""
        if attention_mask is None:
            attention_mask = (input_ids != 0).long()
        b, n = input_ids.shape
        out = torch.zeros(b, n, self.dim, dtype=torch.float32, device=input_ids.device)
        for i in range(b):
            L = int(attention_mask[i].sum().item())
            key = tuple(input_ids[i, :L].tolist())
            if key not in self.table:
                raise KeyError(f"caption tokens not in umT5 cache (len {L}); rerun scripts/v1/text_emb.py")
            out[i, :L] = self.table[key].to(input_ids.device)
            self.hits += 1
        return (out,)


def install_t5_cache(cache_path: str) -> None:
    """Make ``WanT5EncoderModel.from_pretrained`` return a :class:`CachedT5Encoder`."""
    from videox_fun.models import WanT5EncoderModel

    def _from_pretrained(cls, *args: Any, **kwargs: Any) -> CachedT5Encoder:  # noqa: ANN001
        return CachedT5Encoder(cache_path)

    WanT5EncoderModel.from_pretrained = classmethod(_from_pretrained)  # type: ignore[assignment]


# ------------------------------------------------------------------------------------------ 3. masks
def install_bridge_masks(p_bridge: float) -> None:
    """Patch ``get_random_mask`` (module + package re-export) with the bridge-biased sampler."""
    import videox_fun.data as vdata
    import videox_fun.data.utils as vutils

    orig = vutils.get_random_mask
    rng = np.random.default_rng()  # per process; dataloader workers re-seed below via pid
    d = _log_dir()
    stats_dir = os.path.join(d, "mask_stats") if d else ""
    if stats_dir:
        os.makedirs(stats_dir, exist_ok=True)
    state: Dict[str, Any] = {"pid": None, "rng": rng}

    def bridge_or_orig(shape, image_start_only: bool = False):  # noqa: ANN001
        if state["pid"] != os.getpid():  # forked worker: fresh RNG stream
            state["pid"] = os.getpid()
            state["rng"] = np.random.default_rng([os.getpid(), int(time.time())])
        f = int(shape[0])
        if f > 2 and not image_start_only and state["rng"].random() < p_bridge:
            _, _, h, w = shape
            mask = torch.zeros((f, 1, h, w), dtype=torch.uint8)
            mask[1:-1] = 1
            src = "bridge"
        else:
            mask = orig(shape, image_start_only)
            src = "orig"
        exact = bool(f > 2 and int(mask[0].max()) == 0 and int(mask[-1].max()) == 0 and int(mask[1:-1].min()) == 1)
        if stats_dir:
            with open(os.path.join(stats_dir, f"pid{os.getpid()}.jsonl"), "a") as fh:
                fh.write(json.dumps({"src": src, "f": f, "first_last_exact": exact}) + "\n")
        return mask

    vutils.get_random_mask = bridge_or_orig
    vdata.get_random_mask = bridge_or_orig


# ------------------------------------------------------------------------------ 4. log, VAE, guard
_VAE_S = [0.0]


def install_vae_timer() -> None:
    """Accumulate wall seconds spent in ``AutoencoderKLWan3_8.encode`` (synchronised)."""
    from videox_fun.models import AutoencoderKLWan3_8

    orig = AutoencoderKLWan3_8.encode

    def timed_encode(self, *args: Any, **kwargs: Any):  # noqa: ANN001
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = orig(self, *args, **kwargs)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        _VAE_S[0] += time.perf_counter() - t0
        return out

    AutoencoderKLWan3_8.encode = timed_encode


def install_step_logger() -> None:
    """Wrap ``Accelerator.log`` for JSONL step logs and the wall-clock / step-count guard."""
    from accelerate import Accelerator

    orig_log = Accelerator.log
    deadline = float(os.environ.get("OMX_DEADLINE_EPOCH", "0") or 0)
    stop_at = int(os.environ.get("OMX_STOP_AT_STEP", "0") or 0)
    st: Dict[str, Any] = {"t_last": None, "bad": 0, "out_dir": None}

    def log(self, values: Dict[str, Any], step: int | None = None, log_kwargs: Dict | None = None):  # noqa: ANN001
        now = time.time()
        rank = self.process_index
        loss = float(values.get("train_loss", float("nan")))
        dt = None if st["t_last"] is None else now - st["t_last"]
        st["t_last"] = now
        vae_s, _VAE_S[0] = _VAE_S[0], 0.0
        rec = {"step": step, "loss": loss, "step_s": None if dt is None else round(dt, 3),
               "vae_s": round(vae_s, 3), "vae_share": None if not dt else round(vae_s / dt, 4),
               "max_alloc_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
               "max_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 3),
               "time": round(now, 3), "rank": rank}
        d = _log_dir()
        if d:
            with open(os.path.join(d, f"steps_rank{rank}.jsonl"), "a") as fh:
                fh.write(json.dumps(rec) + "\n")
        st["bad"] = 0 if math.isfinite(loss) else st["bad"] + 1
        if st["bad"] >= 50:
            print(f"[omnimix.videox_l1_train] 50 consecutive non-finite losses at step {step}; abort", flush=True)
            os._exit(3)
        out = orig_log(self, values, step=step, log_kwargs=log_kwargs or {})
        # guard: all ranks must agree on the step at which they stop
        flag = torch.tensor([1.0 if ((deadline and now > deadline) or (stop_at and step and step >= stop_at)) else 0.0],
                            device=self.device)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MAX)
        if flag.item() > 0:
            out_dir = os.environ["OMX_OUTPUT_DIR"]
            path = os.path.join(out_dir, f"checkpoint-{step}")
            why = "deadline" if (deadline and now > deadline) else "stop_at_step"
            if not os.path.isdir(path):
                self.save_state(path)
            self.wait_for_everyone()
            if self.is_main_process:
                with open(os.path.join(out_dir, "guard_stop.json"), "w") as fh:
                    json.dump({"step": step, "reason": why, "time": now, "checkpoint": path}, fh)
                print(f"[omnimix.videox_l1_train] guard stop ({why}) at step {step}; saved {path}", flush=True)
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(0)
        return out

    Accelerator.log = log  # type: ignore[assignment]


# -------------------------------------------------------------------------------------- 5. resume
def install_resume_fix() -> None:
    """Wrap load-state pre-hooks so the LoRA weights come from ``lora_diffusion_pytorch_model.safetensors``."""
    from accelerate import Accelerator
    from accelerate.utils import extract_model_from_parallel
    from safetensors.torch import load_file

    orig_register = Accelerator.register_load_state_pre_hook

    def register(self, hook):  # noqa: ANN001
        def wrapped(models: List[nn.Module], input_dir: str) -> None:
            hook(models, input_dir)
            f = os.path.join(input_dir, LORA_FILE)
            has_native = any(os.path.exists(os.path.join(input_dir, n)) for n in ("model.safetensors", "pytorch_model.bin"))
            if not models or has_native or not os.path.exists(f):
                return
            model = extract_model_from_parallel(models[-1])
            sd = load_file(f)
            n_loaded, missing = 0, []
            with torch.no_grad():
                for name, p in model.named_parameters():
                    if "lora_" not in name:
                        continue
                    key = name.replace(".default", "")
                    if key not in sd:
                        missing.append(name)
                        continue
                    p.data.copy_(sd[key].to(device=p.device, dtype=p.dtype))
                    n_loaded += 1
            if missing or n_loaded == 0:
                raise RuntimeError(f"resume: {len(missing)} LoRA params missing in {f} (loaded {n_loaded}), e.g. {missing[:3]}")
            print(f"[omnimix.videox_l1_train] resume: loaded {n_loaded} LoRA tensors from {f}", flush=True)
            models.pop()

        return orig_register(self, wrapped)

    Accelerator.register_load_state_pre_hook = register  # type: ignore[assignment]


def main() -> None:
    """``argv[1]`` is VideoX-Fun's train_lora.py; the rest are its arguments."""
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(0)
    script = os.path.abspath(sys.argv[1])
    install_fp32_lora()
    cache = os.environ.get("OMX_T5_CACHE", "")
    if cache:
        install_t5_cache(cache)
    install_bridge_masks(float(os.environ.get("OMX_BRIDGE_P", "0.65")))
    install_vae_timer()
    install_step_logger()
    install_resume_fix()
    sys.argv = [script] + sys.argv[2:]
    try:
        runpy.run_path(script, run_name="__main__")
    except BaseException as e:  # noqa: BLE001
        if isinstance(e, SystemExit) and not e.code:
            raise
        # exit at once so the launcher tears down the other ranks instead of leaving them in NCCL waits
        import traceback
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)


if __name__ == "__main__":
    main()
