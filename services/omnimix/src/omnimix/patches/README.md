# Runtime patches for vendored third-party code

Nothing under `src/third_party/` is edited. Each patch is a small module here that monkeypatches at
runtime and then runs (or wraps) the unmodified upstream code.

| Patch | Target (VideoX-Fun @ 2f62475b) | Why | Task |
|---|---|---|---|
| `videox_train_lora_fp16.py` | `peft.inject_adapter_in_model` as used by `scripts/wan2.2_fun/train_lora.py` | PEFT casts injected LoRA weights to fp16; the fp16 GradScaler then refuses to unscale ("Attempting to unscale FP16 gradients"). Upcast trainable params to fp32 master weights. | T01 |
| `videox_t5_cache.py` | `Wan2_2FunInpaintPipeline._get_t5_prompt_embeds`, `pipeline.text_encoder` | Encode prompts once with an fp32 umT5, memoise, replace the 11 GB encoder by a dtype stub so latents/autocast stay fp16. | T01 |
| `videox_l1_train.py` | `train_lora.py` via `runpy`: `WanT5EncoderModel.from_pretrained`, `videox_fun.data[.utils].get_random_mask`, `AutoencoderKLWan3_8.encode`, `accelerate.Accelerator.log`, `Accelerator.register_load_state_pre_hook` | (1) fp32 LoRA (above); (2) training reads fp32 umT5 embeddings from `data/v1/text_emb/cache.pt` (keyed by unpadded token ids) instead of running umT5 every step — fp16 umT5 diverges from fp32 on ~30 % of our captions (activations > 65504 clamped; `results/T03/text_emb_verify*.json`); (3) `OMX_BRIDGE_P` (0.70) of masks keep exactly the first and last frame, else the upstream sampler; per-call mask stats; (4) JSONL step log (loss, s/step, VAE seconds, peak memory per rank) and a wall-clock / max-step guard that saves a full `accelerator.save_state` checkpoint on all ranks and exits; (5) resume fix: upstream's save hook writes only the LoRA safetensors but its load hook does not pop the model, so `load_state` looked for `pytorch_model.bin`; the wrapped hook loads the LoRA tensors (all must match) and pops the model. A crash on any rank exits that process immediately so the launcher tears down the others. | T03 |
