"""Run VideoX-Fun's ``train_lora.py`` with fp32 LoRA weights under fp16 AMP (V100).

Why: with ``--use_peft_lora`` the script loads the DiT with ``torch_dtype=weight_dtype``
(fp16 when ``--mixed_precision fp16``) and calls ``peft.inject_adapter_in_model``
(``scripts/wan2.2_fun/train_lora.py`` ~L933-937). PEFT's
``BaseTunerLayer._move_adapter_to_device_of_base_layer`` casts the new LoRA weights to the
base layer dtype, so the trainable parameters are fp16. accelerate's fp16 ``GradScaler``
then refuses to unscale them ("Attempting to unscale FP16 gradients") at
``accelerator.clip_grad_norm_``. Standard AMP needs fp32 master weights.

What this does: wraps ``peft.inject_adapter_in_model`` so that, right after injection,
every ``requires_grad`` parameter that is fp16/bf16 is upcast to fp32 in place (the frozen
DiT stays fp16; the forward still runs in fp16 under the script's autocast). Then it runs
the unmodified third-party script with ``runpy`` as ``__main__``. Nothing under
``src/third_party`` is edited.

Usage (as the script given to ``accelerate launch``)::

    accelerate launch --mixed_precision fp16 src/omnimix/patches/videox_train_lora_fp16.py \
        <path/to/train_lora.py> --use_peft_lora --mixed_precision=fp16 ...
"""
from __future__ import annotations

import os
import runpy
import sys
from typing import Any

import torch


def upcast_trainable_params(model: torch.nn.Module) -> int:
    """Cast every trainable fp16/bf16 parameter of ``model`` to fp32 in place.

    Args:
        model: module whose ``requires_grad`` parameters should become fp32.

    Returns:
        Number of scalar parameters that were upcast.
    """
    n = 0
    for p in model.parameters():
        if p.requires_grad and p.dtype in (torch.float16, torch.bfloat16):
            p.data = p.data.float()
            n += p.numel()
    return n


def install() -> None:
    """Patch ``peft.inject_adapter_in_model`` to upcast the injected LoRA weights to fp32."""
    import peft

    orig = peft.inject_adapter_in_model
    if getattr(orig, "_omnimix_fp32", False):
        return

    def inject_fp32(peft_config: Any, model: torch.nn.Module, *args: Any, **kwargs: Any) -> torch.nn.Module:
        model = orig(peft_config, model, *args, **kwargs)
        n = upcast_trainable_params(model)
        print(f"[omnimix.patches.videox_train_lora_fp16] upcast {n} trainable LoRA params to fp32", flush=True)
        return model

    inject_fp32._omnimix_fp32 = True  # type: ignore[attr-defined]
    peft.inject_adapter_in_model = inject_fp32


def main() -> None:
    """``argv[1]`` is the VideoX-Fun training script; the rest are its arguments."""
    if len(sys.argv) < 2 or (len(sys.argv) == 2 and sys.argv[1] in ("-h", "--help")):
        print(__doc__)
        sys.exit(0)
    script = os.path.abspath(sys.argv[1])
    install()
    sys.argv = [script] + sys.argv[2:]
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
