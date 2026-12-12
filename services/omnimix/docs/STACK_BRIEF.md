# OmniMix bridge stack: brief for the coding agent on dgx11
Scope: Wan2.2-Fun-5B-InP inference and LoRA training with VideoX-Fun on 8× V100-SXM2-32GB (sm_70, fp16 only).
Status: reference brief only. **No scripts were finished in this track.** Everything marked ✓ was read from source on 12 Dec 2026. Items marked ? are open.

## 1. Pinned sources
- ✓ VideoX-Fun `main` = commit `2f62475b6843ab68d3fdbd66d046b578a2d08c25` (11 Dec 2026), licence Apache-2.0. Pin it with `git checkout 2f62475b`. Every line number below refers to this commit.
- ✓ HF `alibaba-pai/Wan2.2-Fun-5B-InP`: revision `d3e911d57ec9e44f1f06dc565387afbe8d28f25f`, licence apache-2.0, not gated. Files (bytes, LFS sha256 prefix):
  | file | bytes | sha256 prefix |
  |---|---|---|
  | diffusion_pytorch_model.safetensors | 10,000,937,656 | 680a45b769e2e6ed |
  | models_t5_umt5-xxl-enc-bf16.pth | 11,361,920,418 | 7cace0da2b446bbb |
  | Wan2.2_VAE.pth | 2,818,839,170 | 20eb789667fa5e60 |
  | google/umt5-xxl/tokenizer.json | 16,837,417 | 6e197b4d3dbd71da |
  | google/umt5-xxl/spiece.model | 4,548,313 | e3909a67b780650b |
  | config.json, configuration.json, google/umt5-xxl/{special_tokens_map,tokenizer_config}.json, README*.md, .gitattributes | small | non-LFS |
  Total **24.20 GB**. At the ~11 MB/s measured on dgx11 this takes ≈37 min. Set `HF_HUB_DISABLE_XET=1`, or use range GETs on `https://huggingface.co/alibaba-pai/Wan2.2-Fun-5B-InP/resolve/<rev>/<file>`. Full sha256 values come from `GET /api/models/alibaba-pai/Wan2.2-Fun-5B-InP/tree/main?recursive=1` (field `lfs.oid`).
- ✓ The local model directory name must contain `wan2.2-fun` (case-insensitive). `get_teacache_coefficients(model_name)` (`videox_fun/models/cache_utils.py` L4-16) matches on the path string. Use `models/Diffusion_Transformer/Wan2.2-Fun-5B-InP/`, the path used in `examples/wan2.2_fun/predict_i2v_5b.py`.

## 2. Python 3.13 / dependency facts
- ✓ `requirements.txt` and `pyproject.toml` (v1.0.1) are **unpinned**. They list: Pillow, einops, safetensors, timm, tomesd, librosa, torch>=2.1.2, torchdiffeq, torchsde, decord, datasets, numpy, scikit-image, opencv-python, omegaconf, SentencePiece, albumentations, imageio[ffmpeg], imageio[pyav], tensorboard, beautifulsoup4, ftfy, func_timeout, onnxruntime, accelerate>=0.25.0, gradio>=3.41.2, diffusers>=0.30.1, transformers>=4.46.2.
- ✓ PyPI (12 Dec 2026) wheel status:
  - decord 0.6.0 ships only `decord-0.6.0-py3-none-manylinux2010_x86_64.whl`. pip will accept it on 3.13; whether it runs there is untested.
  - decord2 3.4.0 has `cp313-manylinux_2_28` wheels, which need glibc ≥ 2.28 (?).
  - onnxruntime 1.32.0 has cp313 wheels.
  - tomesd 0.1.3, pyloudnorm 0.2.0 and beat-this 1.1.0 (PyPI name `beat-this`) are pure `py3-none-any` wheels.
- ✓ **decord is optional for training.** `videox_fun/data/dataset_image_video.py` L25-28 runs `try: from decord import VideoReader` and on `ImportError` falls back to `.utils.AVVideoReader` (PyAV, from imageio[pyav]). Recommended: stay on Python 3.13 with torch 2.6.0+cu124 (already verified on dgx11) and skip decord if it fails. A uv-installed Python 3.11 venv is the fallback only if another package breaks.
- Recommendation (not verified): use torchvision 0.21.0+cu124, the release paired with torch 2.6.0.
- Recommendation (not verified): replace `opencv-python` with `opencv-python-headless`. The non-headless build needs libGL on a headless server, and installing both packages clobbers `cv2`.
- Recommendation (not verified): skip `gradio`; it is UI-only. Run `pip freeze` after install and keep the output.
- ? `videox_fun/utils/__init__.py` eagerly imports `utils_yolo`, `fp4_optimization`, `perf_metrics`, `lora_utils_pdd` and others. Run `python -c "import videox_fun.utils, videox_fun.models, videox_fun.pipeline"` first. That import may pull packages that are not listed in requirements.

## 3. Inference API (`examples/wan2.2_fun/predict_i2v_5b.py`, which is the 5B script; `predict_i2v.py` is A14B)
- ✓ Config: `config/wan2.2/wan_civitai_5b.yaml`.
  - transformer subpath `./`, combination `single`
  - VAE `AutoencoderKLWan3_8` from `Wan2.2_VAE.pth`, temporal ratio 4, spatial ratio 16
  - T5 `models_t5_umt5-xxl-enc-bf16.pth`, tokenizer `google/umt5-xxl`, text_length 512
  - scheduler shift 5.0
- ✓ Loading sequence (copy it verbatim):
  1. `Wan2_2Transformer3DModel.from_pretrained(path, transformer_additional_kwargs=..., low_cpu_mem_usage=True, torch_dtype=weight_dtype)`
  2. `AutoencoderKLWan3_8.from_pretrained(path, additional_kwargs=...).to(weight_dtype)`
  3. `AutoTokenizer.from_pretrained(...)`
  4. `WanT5EncoderModel.from_pretrained(path, additional_kwargs=..., low_cpu_mem_usage=True, torch_dtype=weight_dtype)`; its signature is in `wan_text_encoder.py` L307
  5. scheduler: `FlowMatchEulerDiscreteScheduler` (diffusers) for `"Flow"`, or `FlowUniPCMultistepScheduler` / `FlowDPMSolverMultistepScheduler` from `videox_fun.utils`. For the latter two the script sets config shift=1 and passes `shift` to the call.
  6. `Wan2_2FunInpaintPipeline(transformer=, transformer_2=None, vae=, tokenizer=, text_encoder=, scheduler=)`
  7. `apply_gpu_memory_mode(pipeline, GPU_memory_mode, device, weight_dtype)`
- ✓ `GPU_MEMORY_MODES` (`videox_fun/utils/gpu_memory_mode.py` L37-43): `model_full_load`, `model_cpu_offload`, `model_group_offload`, `sequential_cpu_offload`, `text_encoder_offload`. Each accepts an optional `_and_qfloat8` suffix. The script default is `sequential_cpu_offload`, which is slow; replace it.
  - Estimated weight footprint for full load in fp16: DiT ≈10.0 GB + T5 ≈11.4 GB + VAE (≈1.4 GB in fp16; the .pth is 2.8 GB) ≈ 23 GB before activations.
  - Use `text_encoder_offload` (T5 kept in CPU RAM) or `model_full_load` on an empty 32 GB GPU. Measure both.
- ✓ Start/end images: `get_image_to_video_latent(validation_image_start, validation_image_end, video_length, sample_size)` (`videox_fun/utils/utils.py` L455). It takes paths or PIL images and returns `(input_video, input_video_mask, clip_image)`.
- ✓ Call: `pipeline(prompt, num_frames=, negative_prompt=, height=, width=, generator=, guidance_scale=, num_inference_steps=, boundary=, video=input_video, mask_video=input_video_mask, shift=).videos`. The full signature is in `pipeline_wan2_2_fun_inpaint.py` L472-501, which also accepts `latents`, `prompt_embeds`, `negative_prompt_embeds`, `output_type`, `max_sequence_length=512`.
- ✓ Frame rule: `video_length = (n-1)//4*4+1`. Latent frames = `(n-1)//4+1`. Valid counts are 25, 33, 41, 49. Training used 121 frames.
- ✓ The pipeline checks only that H and W are divisible by 8 (L413). Use multiples of 32 (16× VAE × 2×2 patch).
  - Sequence length (L659-660) = H/16·W/16/4·T.
    - 480×832×33f → **3,510** tokens
    - 384×672×33f → 2,268 tokens
    - 480×832×49f → 5,070 tokens
- ✓ Script defaults:
  - sample_size [704,1280], video_length 121, fps 24
  - guidance 6.0, 50 steps, sampler "Flow", seed 43
  - lora_weight 0.55
  - `enable_teacache=True` with threshold 0.10 and `num_skip_start_steps=5`; `cfg_skip_ratio=0`
  - `weight_dtype=torch.bfloat16`; the comment says to use float16 on V100.
- ✓ LoRA:
  - `merge_lora(pipeline, lora_path, multiplier, device='cpu', dtype=torch.float32, state_dict=None, transformer_only=False, sub_transformer_name="transformer")` (`lora_utils.py` L713)
  - `unmerge_lora(pipeline, lora_path, multiplier=1, device="cpu", dtype=torch.float32, sub_transformer_name="transformer")` (L923)
  - The script calls these with `device=device, dtype=weight_dtype`.
- ✓ Save with `save_videos_grid(videos, path, rescale=False, n_rows=6, fps=12, ...)` (`utils.py` L130). **The default fps is 12; pass fps=24.**
- ✓ 5B inpaint specifics:
  - `is_5b = transformer.config.dim == 3072` (L547). It enables per-token timesteps built from the mask (L683-690).
  - Known latents are re-blended each step when the first latent frame is given (L724-725).

## 4. Text encoder (umT5) handling
- ✓ `weight_dtype = self.text_encoder.dtype` (pipeline L538) sets the latent dtype and the `torch.cuda.amp.autocast(dtype=...)` dtype (L703). **A fp32 T5 inside the pipeline would make latents fp32 and turn autocast off.** Keep the pipeline's T5 in fp16.
- ✓ The Wan T5 is fp16-aware: `fp16_clamp` (`wan_text_encoder.py` L14-15) is applied after every residual (L161-162, L201-204).
- ✓ **Do not pass `prompt_embeds` tensors.**
  - The pipeline concatenates `negative_prompt_embeds + prompt_embeds` (L561) and expects Python lists of per-prompt tensors, which is what `_get_t5_prompt_embeds` returns (L189-231). Tensors would be added elementwise.
  - `check_inputs` calls `.shape` on both (L446-447), which fails for lists.
  - To encode each unique prompt once, memoise `pipeline._get_t5_prompt_embeds` keyed on (prompt, max_sequence_length), then check `torch.isfinite` on the cached embeddings.
- ✓ Training `--low_vram` keeps VAE and T5 on CPU (train_lora.py L264-278, L1384-1387). It shuttles T5 to and from the GPU around encoding (L1629, L1679, L1701).
- ✓ The flag `--enable_text_encoder_in_dataloader` exists. Its behaviour has not been read (?).

## 5. Attention on V100
- ✓ flash_attn (2 and 3) and sageattention imports are wrapped in try/except (`videox_fun/models/attention_utils.py` L11-45).
- ✓ The dispatcher reads `VIDEOX_ATTENTION_TYPE` with default `"FLASH_ATTENTION"` (L289). When no flash backend is installed it falls to `torch.nn.functional.scaled_dot_product_attention` (L341).
- Export `VIDEOX_ATTENTION_TYPE=SDPA` and do not install flash-attn, xformers or sageattention.
- ✓ The SDPA path ignores `q_lens`/`k_lens`, so the text padding mask is disabled; it emits a warning (L335). Upstream behaves the same on non-flash GPUs.

## 6. LoRA training (`scripts/wan2.2_fun/train_lora.py` + `train_lora.sh`)
- ✓ The launcher is written for A14B:
  - `accelerate launch --mixed_precision="bf16"` with `--config_path=config/wan2.2/wan_civitai_i2v.yaml`
  - image/video/token sample size 640, stride 2, 81 frames, bs 1, `--checkpointing_steps=50`, lr 1e-4
  - `--gradient_checkpointing --mixed_precision="bf16" --adam_weight_decay=3e-2 --adam_epsilon=1e-10 --vae_mini_batch=1 --max_grad_norm=0.05`
  - `--random_hw_adapt --training_with_video_token_length --enable_bucket --uniform_sampling`
  - `--train_mode="inpaint" --boundary_type="low" --rank=64 --network_alpha=32 --target_name="q,k,v,ffn.0,ffn.2" --use_peft_lora --low_vram`
- ✓ Changes for 5B on V100:
  - `--config_path=config/wan2.2/wan_civitai_5b.yaml`
  - `--boundary_type="full"` (README_TRAIN_LORA.md L251, L287: single-transformer models like TI2V-5B)
  - `--mixed_precision="fp16"` in both the accelerate flag and the script arg. weight_dtype then becomes fp16 (train_lora.py L859-864).
  - drop `--allow_tf32`, which has no effect on V100
  - set `--video_sample_n_frames` to 25-49
  - set `--video_sample_size`/`--token_sample_size` to 480 or 384
- ✓ All 90 argparse flags exist in train_lora.py, including `--checkpoints_total_limit` (pruning at L1815-1822), `--resume_from_checkpoint` (accepts `latest`, L1426), `--save_state`, `--max_train_steps`, `--fix_sample_size`, `--gradient_checkpointing_save_on_cpu`, `--use_8bit_adam`, `--use_came`, `--lora_skip_name`, `--motion_sub_loss`, `--use_deepspeed`, `--use_fsdp`, `--transformer_path`, `--vae_path`.
- ✓ Validation runs only if `--validation_prompts` is set (L1864). Leave it unset.
- ✓ Metadata (README_TRAIN_LORA.md §2.3 L89-117): a JSON list of `{"file_path": "train/x.mp4", "text": "...", "type": "video"}`. Paths are relative to `--train_data_dir` or absolute. Width/height can be added with `scripts/process_json_add_width_and_height.py --input_file ... --output_file ...` (README L130); the script exists in the tree.
- ✓ Inpaint masks come from `get_random_mask(shape, image_start_only=False)` (`videox_fun/data/utils.py` L115), called in the collate function (train_lora.py L1293). For videos it draws one of 10 mask types with p=[.20,.20,.15,.10,.05,.05,.05,.10,.05,.05]; type 0 is a static rectangle.
- ? Which mask type means "first+last frame known"? A bridge LoRA probably needs that type up-weighted, which would be a code change.

## 7. V100/fp16 pitfalls checklist
1. Every bf16 default must become fp16: `weight_dtype` in predict scripts, `--mixed_precision` (twice in train_lora.sh), and the accelerate config. bf16 on sm_70 is emulated and slow.
2. Watch for NaN/black frames. The fp16 T5 has clamping; the DiT and VAE in fp16 are unverified on this model. QA every output with finite checks and mean luminance, and run fp16 loss-scaling sanity on the first training steps.
3. `_and_qfloat8` modes store float8 weights; V100 has no FP8 compute. Avoid them unless memory forces it (untested).
4. `torch.cuda.amp.autocast` (pipeline L703) is deprecated in torch 2.6 but works; expect FutureWarnings.
5. `GPU_memory_mode` default `sequential_cpu_offload` is very slow. Choose explicitly.
6. dgx11 is shared: check `nvidia-smi` before each launch and pin with `CUDA_VISIBLE_DEVICES`. Training is one process per GPU (DDP); the inference worker uses `--shard/--num-shards` with one process per GPU.
7. ? Interconnect: V100-SXM2 usually means NVLink. Check `nvidia-smi topo -m` before setting `NCCL_P2P_DISABLE`.

## 8. Open questions (resolve on dgx11)
1. Does `import videox_fun.utils` pull undeclared packages?
2. Does decord 0.6.0 run on CPython 3.13? Is glibc ≥ 2.28 present for decord2?
3. What are peak VRAM and seconds per 33-frame 480×832 bridge at 50 steps for `model_full_load` vs `text_encoder_offload`? Does TeaCache 0.10 hold up visually?
4. Do the 5B DiT and Wan2.2 VAE produce NaN/inf in fp16?
5. Which `get_random_mask` index corresponds to first+last-frame conditioning?
6. Does training memory at bs 1, 480×832×33f, rank 32, gradient checkpointing, fp16 fit in 32 GB with and without `--low_vram`? What does `--enable_text_encoder_in_dataloader` actually do?
7. Which diffusers/transformers versions does pip resolve, and is VideoX-Fun at this commit compatible with them?
