# STACK_NOTES: VideoX-Fun and ACE-Step-1.5 entry points for OmniMix (V100, fp16)

Read from source on 12 Dec 2026 (task T01). Paths are relative to the OmniMix repo root unless noted. `VXF/` = `src/third_party/VideoX-Fun` at `2f62475b6843ab68d3fdbd66d046b578a2d08c25`; `ACE/` = `src/third_party/ACE-Step-1.5` at `ca1e85fe9430179831e6bc6be790c332190a3866`. Line numbers come from `grep -n` or `sed -n` at those commits. `?` marks anything not verified. Nothing was run on a GPU or imported for this document; all findings come from reading the source.

---

## Corrections to STACK_BRIEF (docs/STACK_BRIEF.md)

1. **pyproject vs requirements.** The two lists differ. `VXF/requirements.txt` has `librosa` and `onnxruntime`. `VXF/pyproject.toml` (v1.0.1) has neither. The brief said both files list them.
2. **Undeclared imports.** Several packages are imported but declared in neither file:
   - `torchvision` (top-level in `videox_fun/models`, `pipeline`, `data`)
   - `triton` (top-level `import triton` in `videox_fun/models/attention_kernel.py` L20, pulled in by `attention_utils.py` L48)
   - `requests` (top-level in `videox_fun/utils/utils_yolo.py` L6)
   - `tqdm` and `packaging` (both transitive)
   See §1.1.
3. **`videox_fun/utils/__init__.py` imports.** It does import `utils_yolo`, `fp4_optimization`, `perf_metrics` and `lora_utils_pdd` eagerly (L10-74). The heavy optional packages are lazy, though: `ultralytics` (utils_yolo L25), `pandas` (utils.py L739), `av` (utils.py L296), `bitsandbytes` and `came_pytorch` (training_utils `create_optimizer` L2234-2257). The "?" item is resolved in §1.1.
4. **Quant suffixes.** `_and_qfloat8` is not the only suffix. `QUANT_MODES` registers `qfloat8`, `qfloat8_preconverted` and `qfloat4` (`gpu_memory_mode.py` L78, L101, L125). The full `apply_gpu_memory_mode` signature is in §1.3.
5. **`get_image_to_video_latent` input types.** It does not take "paths or PIL images". It takes either an **existing file path `str`** or a **`list` of PIL images** (`utils.py` L457-470). A bare `PIL.Image` goes to the list branch and fails when the code iterates over it.
6. **`save_videos_grid` fps.** `predict_i2v_5b.py` already passes `fps=fps` (L332). The default `fps=12` (`utils.py` L130) only bites when we call `save_videos_grid` ourselves.
7. **Frame counts.** Any `4k+1` count is valid. "Valid counts are 25, 33, 41, 49" is just a sample. The pipeline `__call__` defaults are `num_frames=49, height=480, width=720, boundary=0.875, shift=5`. The script defaults (121 frames, 704×1280) are a separate set.
8. **Argparse flag count.** `train_lora.py` has 91 `add_argument` calls. `add_training_precision_args` (`training_utils.py` L2306-2315; called at train_lora.py L742) adds 2 more: `--full_bf16` and `--gradient_reduce_dtype {auto,fp32}`. Total 93, not 90. **`--full_bf16` forces `mixed_precision="bf16"` (L2318-2327). Never pass it.**
9. **Checkpoint pruning lines.** The pruning code is at train_lora.py L1814-1832, not L1815-1822. **It crashes without `--save_state`.** It sorts every entry that starts with `checkpoint` by `int(x.split("-")[1])`, so a LoRA file named `checkpoint-50.safetensors` raises `ValueError` on the second save. Leave `--checkpoints_total_limit` unset, or use it only together with `--save_state`.
10. **Validation and resume lines.** Validation is gated at L1864 (verified). The `--resume_from_checkpoint latest` handling is at L1426 (verified).
11. **fp16 LoRA training is broken upstream (new, critical).** LoRA params are cast to fp16:
    - non-PEFT path: `network = network.to(weight_dtype)` at L951, then `transformer3d.network = network; transformer3d = transformer3d.to(dtype=weight_dtype)` at L1370-1371
    - PEFT path: the adapter is injected into a transformer that is already fp16 (L921-925, L937)

    With `accelerate --mixed_precision fp16`, `accelerator.clip_grad_norm_` (L1800) unscales through torch's GradScaler. That raises `ValueError("Attempting to unscale FP16 gradients.")` (`.venv/.../torch/amp/grad_scaler.py` L260). **We must patch the script so trainable LoRA params are fp32** (details in §1.6).
12. **5B start+end conditioning (new, critical).** In the 5B branch the end frame is not latent-blended or timestep-masked. When latent frame 0 is known, the pipeline sets `mask[:, :, 1:, :, :] = 1` (pipeline L647-651). Only frame 0 gets the per-token t=0 and re-blending (L683-690, L724-725). The **last frame enters only through the `y` channels** (`mask_latents` + `masked_video_latents`, L680). Training does the same (`train_lora.py` L1750-1758). Expect weaker end-frame adherence than start-frame adherence. That is the case for a bridge LoRA.
13. **`--enable_text_encoder_in_dataloader` behaviour (resolved, see §1.6).** Do not use it.
14. **"first+last frame known" mask type (resolved).** It is `get_random_mask` **index 3**, p=0.10 (`videox_fun/data/utils.py` L139-141, L121).
15. **Hidden bf16 defaults on the training path.** `Wan2_2Transformer3DModel.from_pretrained(..., torch_dtype=torch.bfloat16)` defaults to bf16 (`wan_transformer3d.py` L1222-1225). `train_lora.py` L921-925 calls it without `torch_dtype` and then `.to(weight_dtype)`. The weights are therefore loaded as bf16 and cast to fp16 (a one-time cast, not a runtime problem). `WanT5EncoderModel.from_pretrained` also defaults to `torch_dtype=torch.bfloat16` (`wan_text_encoder.py` L307). Always pass `torch_dtype=torch.float16`.

Everything else marked ✓ in the brief matched the source. Specifically:
- the config yaml keys and the `cache_utils.get_teacache_coefficients` match on `"wan2.2-fun"` (L12-16; our dir `models/alibaba-pai__Wan2.2-Fun-5B-InP` matches)
- the loading order in `predict_i2v_5b.py` L133-259
- the `GPU_MEMORY_MODES` tuple (L37-43)
- `weight_dtype = self.text_encoder.dtype` at pipeline L538 and the autocast at L703
- `fp16_clamp` (`wan_text_encoder.py` L14, L161-162, L201-204)
- the `prompt_embeds` list-vs-tensor pitfall (L231, L447, L561)
- the `is_5b` check at L547 and `seq_len` at L660
- `merge_lora` at L713 and `unmerge_lora` at L923
- the attention try/except imports (L10-45), `VIDEOX_ATTENTION_TYPE` at L289 and the SDPA fallback warning at L335 / call at L341
- the README_TRAIN_LORA boundary notes (L251, L287) and metadata (L89-130)
- `get_random_mask` at L115 and its call at L1293
- `--low_vram` at L264-278, L1384-1387, L1625-1629, L1675-1679 and L1700-1702

---

## 1. VideoX-Fun

### 1.1 Requirements and import-time dependencies
- `VXF/requirements.txt` is unpinned. It lists: Pillow, einops, safetensors, timm, tomesd, librosa, torch>=2.1.2, torchdiffeq, torchsde, decord, datasets, numpy, scikit-image, opencv-python, omegaconf, SentencePiece, albumentations, imageio[ffmpeg], imageio[pyav], tensorboard, beautifulsoup4, ftfy, func_timeout, onnxruntime, accelerate>=0.25.0, gradio>=3.41.2, diffusers>=0.30.1, transformers>=4.46.2.
- `VXF/pyproject.toml` has the same list minus `librosa` and `onnxruntime`.
- Top-level third-party modules imported per subpackage (from `grep '^(import|from)'`):
  - `videox_fun/utils`: torch, diffusers, safetensors, numpy, cv2, imageio, einops, PIL, transformers, tqdm, **requests**, accelerate
  - `videox_fun/models`: diffusers, torch, einops, numpy, transformers, **librosa**, **triton**, safetensors, tqdm, **torchvision**, PIL
  - `videox_fun/pipeline`: diffusers, torch, numpy, PIL, einops, **torchvision**, transformers, tqdm, requests, ftfy, cv2
  - `videox_fun/data`: torch, numpy, PIL, cv2, **torchvision**, einops, **packaging**, **func_timeout**, safetensors, **librosa**
  - `videox_fun/dist`: torch, diffusers, accelerate, einops
- `videox_fun/__init__.py` L7-10 imports `turbox` or `paifuser` only if `find_spec` finds them. L18-21 installs perf metrics only if `VIDEOX_PERF` is set and non-zero. L37 reads `VIDEOX_ACCELERATE_PATCHES` (default "1").
- `.venv` already has torch 2.6.0+cu124, torchvision 0.21.0+cu124, triton 3.2.0 and accelerate 1.15.0 (dist-info listing). Importing triton is harmless on sm_70. The sparse kernels in `attention_kernel.py` are not on the Wan2.2 path (?).
- decord is optional. `videox_fun/data/dataset_image_video.py` L25-28 falls back to `AVVideoReader` (PyAV).

### 1.2 Inference script `VXF/examples/wan2.2_fun/predict_i2v_5b.py`
- Imports (L15-25): `videox_fun.models.{AutoencoderKLWan3_8, AutoTokenizer, Wan2_2Transformer3DModel, WanT5EncoderModel}`, `videox_fun.pipeline.Wan2_2FunInpaintPipeline`, and from `videox_fun.utils`: `FlowDPMSolverMultistepScheduler`, `FlowUniPCMultistepScheduler`, `apply_gpu_memory_mode`, `filter_kwargs`, `get_image_to_video_latent`, `merge_lora`, `save_videos_grid`, `unmerge_lora`. The Euler scheduler is `diffusers.FlowMatchEulerDiscreteScheduler` (L6).
- Module-level defaults:
  - `GPU_memory_mode="sequential_cpu_offload"` (L43)
  - `enable_teacache=True` (L58), `teacache_threshold=0.10` (L66), `num_skip_start_steps=5` (L69), `cfg_skip_ratio=0` (L75)
  - `config_path="config/wan2.2/wan_civitai_5b.yaml"` (L83), `model_name="models/Diffusion_Transformer/Wan2.2-Fun-5B-InP/"` (L85)
  - `sampler_name="Flow"` (L88, also accepts "Flow_Unipc" / "Flow_DPM++"), `shift=5` (L91)
  - `sample_size=[704,1280]`, `video_length=121`, `fps=24` (L106-108)
  - **`weight_dtype=torch.bfloat16` (L112)**; the comment at L110-111 says to use float16 on V100
  - `guidance_scale=6.0`, `seed=43`, `num_inference_steps=50`, `lora_weight=0.55` (L121-125)
- Loading order:
  1. `boundary = config['transformer_additional_kwargs'].get('boundary', 0.900)` (L131)
  2. `Wan2_2Transformer3DModel.from_pretrained(os.path.join(model_name, <low_noise_subpath './'>), transformer_additional_kwargs=..., low_cpu_mem_usage=True, torch_dtype=weight_dtype)` (L133-138); no `transformer_2` because the combination is `single` (L139-147)
  3. VAE `AutoencoderKLWan3_8.from_pretrained(os.path.join(model_name, 'Wan2.2_VAE.pth'), additional_kwargs=...).to(weight_dtype)` (L175-182); the signature is `from_pretrained(cls, pretrained_model_path, additional_kwargs={})` (`wan_vae3_8.py` L1088)
  4. `AutoTokenizer.from_pretrained(model_name/google/umt5-xxl)` (L197-199)
  5. `WanT5EncoderModel.from_pretrained(..., low_cpu_mem_usage=True, torch_dtype=weight_dtype).eval()` (L202-208)
  6. Scheduler (L211-220); for Unipc/DPM++ the script sets `scheduler_kwargs['shift']=1` (L216-217)
  7. `Wan2_2FunInpaintPipeline(transformer=, transformer_2=, vae=, tokenizer=, text_encoder=, scheduler=)` (L223-230)
  8. `apply_gpu_memory_mode(pipeline, GPU_memory_mode, device, weight_dtype)` (L259)
  9. TeaCache (L261-268) and cfg-skip (L270-274)
  10. `merge_lora(pipeline, lora_path, lora_weight, device=device, dtype=weight_dtype)` (L279)
- Frame rule: `video_length = int((video_length-1)//4*4)+1` and `latent_frames = (video_length-1)//4+1` (L284-285).
- Generation call: `get_image_to_video_latent(start, end, video_length=, sample_size=)` (L292), then `pipeline(prompt, num_frames=, negative_prompt=, height=, width=, generator=, guidance_scale=, num_inference_steps=, boundary=, video=input_video, mask_video=input_video_mask, shift=).videos` (L294-308).

### 1.3 Config and memory modes
- `config/wan2.2/wan_civitai_5b.yaml`:
  - `format: civitai`, `pipeline: Wan`
  - `transformer_additional_kwargs`: `transformer_low_noise_model_subpath: ./`, `transformer_combination_type: "single"`, `dict_mapping {in_dim: in_channels, dim: hidden_size}`; there is no `boundary` key, so the script uses 0.900
  - `vae_kwargs`: `vae_type AutoencoderKLWan3_8`, `vae_subpath Wan2.2_VAE.pth`, `temporal_compression_ratio 4`, `spatial_compression_ratio 16`
  - `text_encoder_kwargs`: `text_encoder_subpath models_t5_umt5-xxl-enc-bf16.pth`, `tokenizer_subpath google/umt5-xxl`, `text_length 512`, `vocab 256384`, `dim 4096`, `dim_attn 4096`, `dim_ffn 10240`, `num_heads 64`, `num_layers 24`, `num_buckets 32`
  - `scheduler_kwargs`: `num_train_timesteps 1000`, `shift 5.0`, `use_dynamic_shifting false`, …
  - `image_encoder_kwargs` (CLIP, unused by 5B)
- `VXF/videox_fun/utils/gpu_memory_mode.py`:
  - `GPU_MEMORY_MODES = (model_full_load, model_cpu_offload, model_group_offload, sequential_cpu_offload, text_encoder_offload)` (L37-43)
  - Suffix `_and_<quant>` with quant in {`qfloat8`, `qfloat8_preconverted`, `qfloat4`}
  - `apply_gpu_memory_mode(pipeline, mode, device, weight_dtype=None, *, transformers=None, exclude_module_name=("modulation",), quant_tag=None, sharded_offload=None, sharded_offload_pinned=True, strict=False)` (L792-795)
  - Dispatch (L903-938): `sequential_cpu_offload` → `enable_sequential_cpu_offload`; `model_group_offload` → `safe_enable_group_offload(leaf_level)`; `model_cpu_offload` → `enable_model_cpu_offload`; `text_encoder_offload` → `_place_text_encoder_offload` (L646-660: a whole-component swap that keeps the T5 in pinned CPU RAM and drops the transformer before decode; it falls back to streaming); `model_full_load` → `_place_full_load`
  - An unknown mode silently does `pipeline.to(device)` unless `strict=True`. **Pass `strict=True`.**

### 1.4 `get_image_to_video_latent` (`VXF/videox_fun/utils/utils.py` L455)
- Signature: `(validation_image_start, validation_image_end, video_length, sample_size)`. `sample_size=[H, W]`.
- Start and end given:
  - A `str` that is an existing file is opened with `.convert("RGB")` and resized to `[W, H]`. Otherwise the argument is treated as a list of PIL images (no RGB convert).
  - `input_video` is the start frame tiled over T, with the last frame replaced by the end image (L497-499). It is divided by 255, giving shape `(1, 3, T, H, W)` in [0, 1].
  - `input_video_mask` has shape `(1, 1, T, H, W)`: 0 = known (frame 0 and frame −1), 255 = generate.
  - A list of k end images fills the last k frames (L489-495).
- Returns `(input_video, input_video_mask, clip_image)`.

### 1.5 `Wan2_2FunInpaintPipeline.__call__` (`VXF/videox_fun/pipeline/pipeline_wan2_2_fun_inpaint.py` L472-501)
```
prompt=None, negative_prompt=None, height=480, width=720, video=None, mask_video=None,
num_frames=49, num_inference_steps=50, timesteps=None, guidance_scale=6, num_videos_per_prompt=1,
eta=0.0, generator=None, latents=None, prompt_embeds=None, negative_prompt_embeds=None,
output_type="pil", return_dict=True, callback_on_step_end=None, attention_kwargs=None,
callback_on_step_end_tensor_inputs=["latents"], max_sequence_length=512, boundary=0.875,
comfyui_progressbar=False, shift=5
```
- `num_videos_per_prompt` is forced to 1 (L513).
- `check_inputs` requires H and W divisible by 8 (L413). It raises if both `negative_prompt` and `negative_prompt_embeds` are given (L440-445). It compares `.shape` of the two embeds (L446-447).
- **dtype:**
  - `weight_dtype = self.text_encoder.dtype` (L538) sets the latents' dtype (`prepare_latents`, L594-603), the mask latents and `y` (L610-651, L680), and `torch.cuda.amp.autocast(dtype=weight_dtype)` (L703).
  - `_get_t5_prompt_embeds` defaults `dtype = self.text_encoder.dtype` (L198).
  - `init_video` and `mask_condition` are fp32 (L588, L620). The VAE encode/decode uses `self.vae.dtype` (L351, L362, L378). `decode_latents` returns fp32 numpy in [0, 1] (L377-382).
  - Keep the T5 in fp16 in the pipeline, or latents become fp32.
- **prompt_embeds:** `_get_t5_prompt_embeds(prompt, num_videos_per_prompt=1, max_sequence_length=512, device=None, dtype=None)` (L189-231) returns a **list** of `[L_i, 4096]` tensors trimmed to the true token length (L231). CFG concatenates with `negative_prompt_embeds + prompt_embeds` (L561), which is list concatenation. Passing tensors breaks this, and passing lists breaks `check_inputs` (L447) and `batch_size = prompt_embeds.shape[0]` (L535) when `prompt=None`. To cache T5, wrap or memoise `_get_t5_prompt_embeds` and keep passing `prompt=`.
- **`y` is required.** It is defined only when `video is not None` (L675-680). With `video=None` the transformer call (L704-710) raises `NameError`. Always pass `video` and `mask_video` (an all-255 mask gives T2V, L610-616).
- **5B path** (`is_5b = transformer.config.dim == 3072`, L547):
  - per-token timesteps `temp_ts = mask[0][0][:, ::2, ::2] * t`, padded to `seq_len` (L683-690)
  - first-frame re-blend after each scheduler step (L724-725)
  - end-frame caveat: see Corrections #12
- `seq_len = ceil(H/16 * W/16 / (2*2) * T_lat)` (L659-660).
- Samplers: `FlowMatchEulerDiscreteScheduler` calls `retrieve_timesteps(..., mu=1)` (L566-567), `FlowUniPC` calls `set_timesteps(shift=shift)` (L568-570), DPM++ uses `get_sampling_sigmas(steps, shift)` (L571-576).

### 1.6 LoRA training (`VXF/scripts/wan2.2_fun/train_lora.py`, `train_lora.sh`)
- **Upstream `train_lora.sh` (A14B)** sets:
  - `accelerate launch --mixed_precision="bf16"` (L9), `--config_path=config/wan2.2/wan_civitai_i2v.yaml` (L10)
  - sample sizes 640, stride 2, 81 frames, bs 1, `video_repeat=1`, 8 workers, `checkpointing_steps=50`, lr 1e-4, `seed=42`
  - `--gradient_checkpointing --mixed_precision="bf16"` (L29), `adam_weight_decay=3e-2`, `adam_epsilon=1e-10`, `vae_mini_batch=1`, `max_grad_norm=0.05`
  - `--random_hw_adapt --training_with_video_token_length --enable_bucket --uniform_sampling --train_mode="inpaint" --boundary_type="low" --rank=64 --network_alpha=32 --target_name="q,k,v,ffn.0,ffn.2" --use_peft_lora --low_vram`
- **Argparse flags that matter** (line: default):
  - data: `--pretrained_model_name_or_path` 285:None, `--train_data_dir` 305:None, `--train_data_meta` 313:None, `--output_dir` 344:'sd-model-finetuned', `--seed` 356:None (auto-filled by `initialize_training_seed`, training_utils L2122-2129)
  - batch and schedule: `--train_batch_size` 372:16, `--vae_mini_batch` 375:32, `--num_train_epochs` 378:100, `--max_train_steps` 379:None, `--gradient_accumulation_steps` 385:1
  - memory: `--gradient_checkpointing` 391, `--gradient_checkpointing_save_on_cpu` 396
  - optimiser: `--learning_rate` 401:1e-4, `--lr_scheduler` 413:'constant', `--lr_warmup_steps` 422:500, `--use_8bit_adam` 425, `--allow_tf32` 428, `--dataloader_num_workers` 447:0, `--adam_weight_decay` 457:1e-2, `--adam_epsilon` 458:1e-8, `--max_grad_norm` 459:1.0
  - precision and logging: `--mixed_precision` 483:None {no, fp16, bf16}, `--report_to` 494:'tensorboard'
  - checkpoints: `--checkpointing_steps` 504:500, `--checkpoints_total_limit` 513:None, `--resume_from_checkpoint` 519:None
  - LoRA: `--rank` 551:128, `--network_alpha` 557:64, `--use_peft_lora` 563
  - text encoder and sampling: `--enable_text_encoder_in_dataloader` 577, `--uniform_sampling` 574, `--enable_bucket` 580, `--random_hw_adapt` 589, `--training_with_video_token_length` 592
  - sizes: `--token_sample_size` 615:512, `--video_sample_size` 621:512, `--image_sample_size` 627:512, `--fix_sample_size` 633:None, `--video_sample_stride` 638:4, `--video_sample_n_frames` 644:17, `--video_repeat` 650:0
  - config and saving: `--config_path` 656:None, `--save_state` 676, `--tokenizer_max_length` 678:512
  - modes: `--low_vram` 690, `--boundary_type` 693:'low' {low, high, full}, `--train_mode` 701:'normal' (anything else enables inpaint), `--weighting_scheme` 710:'none'
  - targets: `--lora_skip_name` 729, `--target_name` 735
- **Changes for 5B on V100:**
  - `--config_path=config/wan2.2/wan_civitai_5b.yaml`
  - `--boundary_type=full`: the transformer loads from `transformer_low_noise_model_subpath` (L917-918) and timesteps cover all 1000 (L1501-1503)
  - `--train_mode=inpaint`
  - `--mixed_precision=fp16` on **both** `accelerate launch` and the script. The script passes `mixed_precision=args.mixed_precision` to `Accelerator(...)` (L780-785), and `weight_dtype` follows `accelerator.mixed_precision` (L859-864).
  - no `--full_bf16`, no `--allow_tf32`
  - frames 25-49, sizes 384-480
  - the fp32-LoRA patch below
- **Mixed precision:**
  - The VAE and T5 are cast to `weight_dtype` (L1384-1387).
  - The transformer is loaded bf16 and then `.to(weight_dtype)` (L921-925). All of it is frozen (`requires_grad_(False)`, L928-930).
  - The LoRA network is cast to `weight_dtype` (L951, L1371).
  - Forward runs under `torch.cuda.amp.autocast(dtype=weight_dtype)` (L1762). The loss is computed in fp32 (`noise_pred.float()`, L1772-1784).
  - `accelerator.backward(loss)` (L1798) uses accelerate's GradScaler under fp16, so fp16 trainable params make `clip_grad_norm_` (L1800) raise.
  - **Patch (OmniMix wrapper, not an in-place edit):** after L1371 and before `accelerator.prepare`, cast `p.data = p.data.float()` for every `p` in `trainable_params`. Base weights stay fp16. The optimizer keeps the same Parameter objects, because `Module._apply` swaps `.data`. Smoke-test that the first 3 steps produce finite loss and a non-zero scale.
  - Gradient checkpointing: `transformer3d.enable_gradient_checkpointing()` (L1051-1052); the per-block checkpoint is at `wan_transformer3d.py` L1021-1101.
- **Text encoder:**
  - Default: the T5 runs in the main loop, tokenised with `padding="max_length"`, `max_length=--tokenizer_max_length`, called with `attention_mask`, and trimmed per sample to `seq_lens` (L1684-1698). This matches inference.
  - `--low_vram`: the VAE and T5 are placed on CPU (L1384-1387). Each step the VAE moves to GPU for encoding while the T5 moves to CPU (L1625-1629), then they swap (L1675-1679), and the T5 goes back to CPU after encoding (L1700-1702).
  - **`--enable_text_encoder_in_dataloader`:** the T5 runs inside `collate_fn` (L1311-1324), on the device it was loaded to, because it is never moved (L1386-1387), so in practice CPU. It is called **without `attention_mask` and without trimming** to `seq_lens`, so the embeddings are 512 tokens of padding-polluted context. The main loop then uses `batch['encoder_hidden_states']` as is (L1681-1682). That differs from inference, so **do not use it**.
- **Inpaint masks:**
  - `get_random_mask(shape=(f,c,h,w), image_start_only=False)` (`videox_fun/data/utils.py` L115-210) is called in `collate_fn` when `train_mode != "normal"` (L1292-1297).
  - Convention: 1 = generate, 0 = known. `mask_pixel_values = pixel_values * (1 - mask)`.
  - Video probabilities `p=[.20,.20,.15,.10,.05,.05,.05,.10,.05,.05]` (L121) for these types:
    - 0: static rectangle
    - 1: everything masked (T2V)
    - 2: first k∈[1,4] frames known
    - **3: first k and last k frames known, k∈[1,4] (bridge-like)**
    - 4: spatio-temporal box
    - 5: random pixels
    - 6: random small boxes
    - 7: ellipse
    - 8: circle
    - 9: random whole frames
  - Images use `[0, 1, 7, 8]` with p=`[.2, .7, .05, .05]` (L123).
  - The T2V flag zeroes `inpaint_latents` for 90% of all-masked samples (L1616-1623, L1669).
  - For a bridge LoRA, up-weight type 3 with k=1. Do it by monkeypatching `videox_fun.data.utils.get_random_mask` from an `omnimix.patches` module (note: `train_lora.py` imports the name directly at L67, so patch `train_lora.get_random_mask` too).
- **Dataset** (`ImageVideoDataset`, `dataset_image_video.py`):
  - `ann_path` ending in `.csv` is read with `csv.DictReader` (L108-110); `.json` uses `json.load` (L111-112).
  - Required per item: `file_path` and `text`. `type` ∈ {`video`, `image`} defaults to `image` (L181-182, L246, L265).
  - `file_path` is joined to `data_root` (`--train_data_dir`) unless `data_root` is None (L184-188).
  - Optional `width` and `height` are used by the bucket sampler (`bucket_sampler.py` L174, L249).
  - `scripts/process_json_add_width_and_height.py` exists.
- **Save format:**
  - Without `--save_state`: every `--checkpointing_steps` (L1812) and at the end (L1905-1925), the script writes `output_dir/checkpoint-{step}.safetensors`. For PEFT that is the `get_peft_model_state_dict` output plus `checkpoint-{step}-compatible_with_comfyui.safetensors` (kohya keys `lora_unet__…`, via `convert_peft_lora_to_kohya_lora`).
  - For the non-PEFT `create_network` path, `network.save_weights(file, weight_dtype, None)` saves an fp16 kohya-format safetensors (`lora_utils.py` L365-389, prefix `lora_unet`, L199).
  - With `--save_state`: `accelerator.save_state(output_dir/checkpoint-{step})`, whose hook also writes `lora_diffusion_pytorch_model.safetensors` (L984-1030).
  - `merge_lora` reads the kohya format.
- **Attention:**
  - `VXF/videox_fun/models/attention_utils.py` guards imports: `flash_attn_interface` (L10-14), `flash_attn` (L16-20) and the `sageattention*` packages (L22-45) are all optional.
  - `attention(...)` reads `VIDEOX_ATTENTION_TYPE` (default `"FLASH_ATTENTION"`, L289) and `VIDEOX_FA_VERSION` (L290-291).
  - With no flash package installed, the fallback is `F.scaled_dot_product_attention` without the padding mask (L332-344). The `dtype` argument (bf16 default, L284) is only used on the flash path.
  - The model passes `dtype = x.dtype` down (`wan_transformer3d.py` L900, L1061, L1095), so the bf16 defaults on block `forward(..., dtype=torch.bfloat16)` (L276, L314, L358, L401) are overridden at runtime.
- **bf16 hard-coding on the 5B path (grep `bfloat16`):**
  - The `from_pretrained` defaults (Corrections #15).
  - `predict_i2v_5b.py` L112.
  - `train_lora.sh` L9 and L29.
  - `--full_bf16`.
  - `get_autocast_dtype()` (`utils.py` L763-782) correctly returns fp16 on sm < 8.0.
  - The `training_utils.py` L3031-3068 bf16 casts belong to the full_bf16/FSDP paths (?) and are not used in our DDP run.

---

## 2. ACE-Step-1.5

### 2.1 Requirements
- `ACE/pyproject.toml` v1.5.0: **`requires-python = ">=3.11,<3.13"`**, so it needs a separate Python 3.11 or 3.12 venv, not 3.13.
  - Linux x86_64 pins `torch==2.10.0+cu128`, `torchvision==0.25.0+cu128`, `torchaudio==2.10.0+cu128`.
  - Other deps: `transformers>=4.51.0,<4.58.0`, `diffusers>=0.37.0`, `accelerate>=1.12.0`, `peft>=0.18.0`, `lycoris-lora`, `lightning>=2.0.0`, `vector-quantize-pytorch>=1.27.15`, `torchcodec>=0.9.1`, `torchao>=0.16,<0.17`, `nano-vllm`, `modelscope`, `numba`, `soundfile`, `loguru`, `diskcache`, `gradio==6.2.0`, `fastapi`, `uvicorn`, `pytorch-wavelets`, `pywavelets`, `toml`, `typer-slim`, `setuptools<72`.
- `ACE/requirements.txt` adds `triton>=3.0.0` (linux), **`flash-attn` (linux x86_64)**, `xxhash` and `safetensors==0.7.0`. Skip `flash-attn` on V100.
- ? Whether torch 2.10+cu128 wheels still support sm_70. Volta support was being phased out in CUDA 12.8+ builds, so pin an older torch (e.g. 2.6.0+cu124, as in `.venv`) and test.

### 2.2 Checkpoint layout
- `initialize_service` resolves `checkpoint_dir` as `str(get_checkpoints_dir())` if `ACESTEP_CHECKPOINTS_DIR` is set, else `os.path.join(project_root, "checkpoints")` (`ACE/acestep/core/generation/handler/init_service_orchestrator.py` L122-129; `acestep/model_downloader.py` L344-359).
- It expects `MAIN_MODEL_COMPONENTS = ["acestep-v15-turbo", "vae", "Qwen3-Embedding-0.6B", "acestep-5Hz-lm-1.7B"]` (`model_downloader.py` L307-312). If any is missing it **auto-downloads** (`init_service_downloads.py` L31-48).
- `models/ACE-Music__Ace-Step1.5/` (from `ls`) contains exactly those four directories:
  - `acestep-v15-turbo/{config.json, configuration_acestep_v15.py, modeling_acestep_v15_turbo.py, model.safetensors, silence_latent.pt}`
  - `vae/{config.json, diffusion_pytorch_model.safetensors}`
  - `Qwen3-Embedding-0.6B/…`
  - `acestep-5Hz-lm-1.7B/…`

  So `ACESTEP_CHECKPOINTS_DIR=$PROJ/models/ACE-Music__Ace-Step1.5` and `config_path="acestep-v15-turbo"` work with no download.
- **Write-into-models caveat:** `_sync_model_code_if_needed` (`init_service_downloads.py` L65-76) copies `ACE/acestep/models/turbo/*.py` over the checkpoint's `.py` files when their sha256 differ (`model_downloader.py` L60-95). Our `configuration_acestep_v15.py` and `modeling_acestep_v15_turbo.py` differ from `ACE/acestep/models/turbo/` (`cmp`), so the first `initialize_service` **will overwrite them in `models/`**. To avoid that, point `ACESTEP_CHECKPOINTS_DIR` at `$PROJ/cache/acestep_ckpt/`, where `acestep-v15-turbo/` is a real dir containing symlinks to the weights and the other three components are symlinks.
- Loading:
  - The DiT loads via `AutoModel.from_pretrained(path, trust_remote_code=True, attn_implementation=…, dtype=self.dtype)` (`init_service_loader.py` L173-179).
  - The VAE is `AutoencoderOobleck.from_pretrained(<ckpt>/vae)` cast to `_get_vae_dtype` (`init_service_loader_components.py` L19-66).
  - The text encoder is `AutoModel.from_pretrained(<ckpt>/Qwen3-Embedding-0.6B).to(self.dtype)` (same file, L72-82).
  - `silence_latent.pt` is loaded from the DiT dir (`init_service_loader.py` L211-216).

### 2.3 Repaint API (Python)
- Handler: `from acestep.handler import AceStepHandler`. The class is at `ACE/acestep/handler.py` L62 and is built from mixins. `__init__(self)` takes no args (L103).
- Init: `handler.initialize_service(project_root, config_path, device="auto", use_flash_attention=False, compile_model=False, offload_to_cpu=False, offload_dit_to_cpu=False, quantization=None, prefer_source=None, use_mlx_dit=True, vae_checkpoint=None) -> (status_msg, ok)` (`init_service_orchestrator.py` L48-61).
- High-level call: `acestep.inference.generate_music(dit_handler, llm_handler, params: GenerationParams, config: GenerationConfig, save_dir=None, progress=None) -> GenerationResult` (`ACE/acestep/inference.py` L514-521).
- `GenerationParams` (`inference.py` L55-233) fields for repaint:
  - `task_type="repaint"` (L111; one of text2music, cover, repaint, lego, extract, complete)
  - `src_audio=<path>` (L116)
  - `repainting_start: float = 0.0` (s, L172)
  - `repainting_end: float = -1` (s, L173; <0 becomes None, which means the end of the source, `generate_music_request.py` L113-114, `padding_utils.py` L124-136)
  - `chunk_mask_mode="auto"` (L174; "explicit" gives a 0/1 mask, "auto" sets the chunk mask to 2.0 and lets the model decide, `conditioning_masks.py` L74-77)
  - `repaint_latent_crossfade_frames=10` (25 Hz frames, L175)
  - `repaint_wav_crossfade_sec=0.0` (L176)
  - `repaint_mode="balanced"` (L177; conservative, balanced or aggressive)
  - `repaint_strength=0.5` (L178)
  - text and metadata: `caption`, `lyrics` (L124), `bpm: Optional[int]` (L129), `keyscale: str` (e.g. "C Major", "Am", L130), `timesignature: str` ("2", "3", "4" or "6", L131), `duration` (L132; ignored for repaint, which locks to the source length, inference.py L837-841)
  - sampling: `inference_steps=8` (L145), `guidance_scale=7.0` (turbo ignores it), `shift=1.0`, `seed=-1`
  - `GenerationConfig(batch_size=2, use_random_seed=True, seeds=None, audio_format="flac", …)` (L236-262)
- **`repaint_strength` direction:** the comment at L178 ("0.0=aggressive, 1.0=conservative") is **inverted**. The source maps `inv = 1 - strength` to `injection_ratio` (`generate_music.py` L42-49): strength=1.0 means pure diffusion, 0.0 means maximum preservation. `conservative` gives (1.0, 25 frames, 0.05 s); `aggressive` gives (0, 0, 0).
- Mask mechanics (`conditioning_masks.py` L44-107):
  - latent frame = `int(sec * sample_rate // 1920)`, i.e. 25 Hz at 48 kHz
  - the source latent is replaced by the silence latent inside [start, end)
  - `repaint_mask` is True inside the range (generate); outside it, `apply_repaint_step_injection` forces `xt` back to the noised source at each step (`repaint_step_injection.py` L6-31)
  - unless `repaint_mode=="aggressive"`, a waveform splice is applied afterwards (`generate_music.py` L479-495)
- Lower level: `AceStepHandler.generate_music(captions, global_caption="", lyrics="", bpm=None, key_scale="", time_signature="", vocal_language="en", inference_steps=8, guidance_scale=7.0, use_random_seed=True, seed=-1, reference_audio=None, audio_duration=None, batch_size=None, src_audio=None, audio_code_string="", repainting_start=0.0, repainting_end=None, instruction=…, …, task_type="text2music", …, chunk_mask_mode="auto", repaint_latent_crossfade_frames=10, repaint_wav_crossfade_sec=0.0, repaint_mode="balanced", repaint_strength=0.5, …)` (`core/generation/handler/generate_music.py` L195-245). Note the different names here: `key_scale` and `time_signature`. `inference.generate_music` maps `params.keyscale` to `key_scale` and so on (inference.py L557-559, L845-851).
- **Instrumental:** `GenerationParams.instrumental` (L125) is **not consumed** by `generate_music` or the handler (a grep for `.instrumental` in `inference.py` and `core/generation` finds no consumer). Request instrumental with `lyrics="[Instrumental]"` (docstring L62; the training preprocess default is `preprocess.py` L262).
- **5 Hz LM is not needed for repaint.** `DIRECT_CONDITIONING_TASKS = {"cover","cover-nofsq","repaint","extract","complete","lego"}` (inference.py L36-38) gives `skip_lm` (L654). `use_lm` also needs `llm_handler is not None and llm_handler.llm_initialized` (L655), so `llm_handler=None` is fine. For text2music without the LM, set `thinking=False, use_cot_metas=False, use_cot_caption=False, use_cot_language=False` (L203-212) and pass `llm_handler=None`.

### 2.4 LoRA training
- Entry point `ACE/train.py`: subcommands `vanilla`, `fixed` (recommended: continuous timesteps + CFG dropout) and `estimate` (L1-16).
  - Example: `python train.py fixed --checkpoint-dir ./checkpoints --model-variant turbo --dataset-dir <preprocessed tensors> --output-dir …`
- Flags (`acestep/training_v2/cli/args.py`):
  - `--lr`, `--batch-size`, `--gradient-accumulation`, `--epochs`, `--warmup-steps`, `--max-grad-norm`, `--seed`, `--shift`
  - `--gradient-checkpointing`, `--offload-encoder`, `--adapter-type`, `--rank`, `--alpha`, `--dropout`, `--target-modules`, `--attention-type`
  - `--output-dir`, `--save-every`, `--resume-from`
  - preprocessing: `--preprocess --audio-dir --dataset-json --tensor-output --max-duration`, `--cfg-ratio`
  - `--precision {auto,bf16,fp16,fp32}` (L200-205), `--num-devices`
- Dataset JSON: a list, or `{"samples": [...]}` (`preprocess_discovery.py` L42, L108). Each entry has `audio_path` or `filename` plus `caption`, `lyrics` (default `"[Instrumental]"`), `bpm`, `keyscale`, `timesignature`, `duration`, `genre`, `is_instrumental`, `custom_tag`, `prompt_override` (`preprocess.py` L261-302; `preprocess_prompt.py` L63-66).
- **Precision:** `--precision auto` on CUDA resolves to **bf16 regardless of compute capability** (`training_v2/gpu_utils.py` L113-115; `fixed_lora_module.py` L108-109, L127-128). **Pass `--precision fp16`**, which maps to Lightning Fabric `"16-mixed"` (`fixed_lora_module.py` L123-124; Fabric at `trainer_fixed.py` L269-274).
  - ? Whether the LoRA params stay fp32 under fp16 (same GradScaler risk as VideoX-Fun). Smoke-test it.
  - The training model loader tries `flash_attention_2`, then `sdpa`, then `eager` (`training_v2/model_loader.py` L148-152). It has no pre-Ampere eager preference, unlike inference, so pass `--attention-type` if it maps to this (?).

### 2.5 dtype, attention and environment on V100
- **`ACESTEP_USE_FLASH_ATTENTION`** is read only by the server entry points (`ACE/acestep/api/startup_model_init.py` L51, `ACE/acestep/api/http/model_init_service.py` L104, `ACE/openrouter/openrouter_api_server.py` L539; default `True`); the Python API ignores it, so pass `use_flash_attention=False` to `initialize_service`. **`ACESTEP_DTYPE` is not read anywhere**: it only appears in the NaN error hint "Float16 overflow on pre-Ampere GPU — set ACESTEP_DTYPE=float32" (`ACE/acestep/core/generation/handler/generate_music_decode.py` L79). To run fp32 on V100, cast the DiT yourself (as `scripts/smoke_ace.py` does for its fallback). (Corrected by the T01 lead after `grep -rn`; the first draft said neither variable exists.)
- dtype is chosen automatically in `initialize_service`: on CUDA, `gpu_config.cuda_supports_bfloat16()` (capability major ≥ 8, `ACE/acestep/gpu_config.py` L111-121) selects bf16, otherwise **float16** (`init_service_orchestrator.py` L91-99). `ACESTEP_ROCM_DTYPE` applies only on ROCm.
- VAE dtype via `_get_vae_dtype`: fp16 on pre-Ampere CUDA, fp32 on CPU (`memory_utils.py` L199-216).
- Attention: flash-attn is used only if `use_flash_attention=True` and it is available. Otherwise, on CUDA without bf16 it **forces `attn_implementation="eager"`**, citing fp16 SDPA softmax overflow producing NaN/Inf latents (issues #924 and #927). The fallback chain is eager, then sdpa (`init_service_loader.py` L144-166).
- nano-vllm (LM) guards its `flash_attn` import (`acestep/third_parts/nano-vllm/nanovllm/layers/attention.py` L27-31) and has SDPA fallbacks (L124-260, L359-385). `docs/en/GPU_COMPATIBILITY.md` L53-61 says Volta (7.0) can use the nano-vllm backend.
- Env vars actually read:
  - `ACESTEP_CHECKPOINTS_DIR`, `ACESTEP_VAE_CHECKPOINT`, `ACESTEP_DEVICE`
  - `ACESTEP_OFFLOAD_TO_CPU`, `ACESTEP_VAE_ON_CPU`, `ACESTEP_VAE_DECODE_CHUNK_SIZE`
  - `ACESTEP_LM_BACKEND`, `ACESTEP_LM_DEVICE`, `ACESTEP_LM_MODEL_PATH`, `ACESTEP_LM_OFFLOAD_TO_CPU`, `ACESTEP_INIT_LLM`
  - `ACESTEP_TMPDIR`, `ACESTEP_PROJECT_ROOT`, `ACESTEP_CONFIG_PATH`, `ACESTEP_DOWNLOAD_SOURCE`, `ACESTEP_DISABLE_TQDM`
  - `MAX_CUDA_VRAM`, `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`

  Exact semantics per variable: ? (most are only read in the CLI, API or UI layers).

---

## 3. V100 checklist
1. **Venvs:** VideoX-Fun uses the existing Python 3.13 `.venv` (torch 2.6.0+cu124). ACE-Step needs **Python 3.11 or 3.12** (`requires-python <3.13`); build a separate `.venv-ace` with torch 2.6.0+cu124 rather than the 2.10+cu128 pin (sm_70 support ?). Install neither `flash-attn`, `xformers` nor `sageattention`.
2. **Env:** `VIDEOX_ATTENTION_TYPE=SDPA`, `ACESTEP_CHECKPOINTS_DIR=$PROJ/cache/acestep_ckpt` (the symlink farm from §2.2), `HF_HUB_DISABLE_XET=1`, `TRITON_CACHE_DIR` and `TORCHINDUCTOR_CACHE_DIR` under `$PROJ/cache`.
3. **Wan inference:**
   - `weight_dtype=torch.float16` everywhere, with an explicit `torch_dtype=torch.float16` in every `from_pretrained`
   - `apply_gpu_memory_mode(pipe, "model_full_load" | "text_encoder_offload", device, torch.float16, strict=True)`; no `_and_qfloat*`
   - always pass `video` and `mask_video` built by `get_image_to_video_latent(path_or_list_start, path_or_list_end, video_length=4k+1, sample_size=[H,W])` with H and W multiples of 32
   - keep the pipeline T5 fp16; cache prompts by memoising `_get_t5_prompt_embeds` and do not pass `prompt_embeds`
   - check `torch.isfinite` on the embeds, the latents (via `callback_on_step_end`) and the output video
4. **Wan LoRA training:**
   - `accelerate launch --mixed_precision fp16 … --mixed_precision fp16 --config_path config/wan2.2/wan_civitai_5b.yaml --boundary_type full --train_mode inpaint --gradient_checkpointing --low_vram --use_peft_lora --rank 32-64 --network_alpha … --target_name q,k,v,ffn.0,ffn.2 --video_sample_n_frames 25-49 --video_sample_size 384-480 --token_sample_size 384-480 --train_batch_size 1 --seed …`
   - no `--full_bf16`, `--allow_tf32`, `--enable_text_encoder_in_dataloader`, or `--checkpoints_total_limit` (unless `--save_state` is set)
   - **apply the fp32-trainable-params patch** (§1.6) and the bridge-biased `get_random_mask` patch via `src/omnimix/patches/`
   - one process per GPU (DDP); `--gradient_reduce_dtype fp32` is optional
5. **ACE-Step inference:**
   - `AceStepHandler().initialize_service(project_root=$PROJ/cache/acestep_ckpt/.., config_path="acestep-v15-turbo", device="cuda", use_flash_attention=False)`; expect fp16 + eager attention, and check that the status message says so
   - repaint with `GenerationParams(task_type="repaint", src_audio=…, repainting_start=s0, repainting_end=s1, caption=…, lyrics="[Instrumental]", bpm=…, keyscale="A minor", timesignature="4", inference_steps=8, thinking=False, use_cot_metas=False, use_cot_caption=False, use_cot_language=False)` and `llm_handler=None`
   - check `np.isfinite` on the audio
6. **ACE-Step training:** `python train.py fixed … --precision fp16`; smoke-test for the GradScaler/fp16-param issue and for NaN.
7. **Shared host:** run `nvidia-smi` before loading; if a foreign process is present, call `torch.cuda.set_per_process_memory_fraction(11/32)`.

---

## 4. T01 integration notes (what the smoke tests actually use; measured on dgx11 GPU 7)
- **One venv for both stacks.** ACE-Step-1.5 is *not* installed; it runs from source via `PYTHONPATH` (`env/activate.sh`) in the Python 3.13 `.venv` with torch 2.6.0+cu124. Its `requires-python <3.13` pin is therefore not enforced. `acestep.inference` and `acestep.handler` import in `.venv` (`results/T01_imports/metrics.json`); the full fp16 repaint runs there (`results/smoke/ace.json`: handler picked fp16 + eager attention, 8 steps in 3.48 s, peak 8.29 GiB, no NaN). A `.venv-ace` (Python 3.12) remains the fallback if a 3.13-only problem appears.
- **lycoris-lora pinned `<4` (3.4.0).** lycoris-lora 4.1.3 registers `torch.library.custom_op`s annotated with `list[int]`, which torch 2.6's `infer_schema` rejects, so `import acestep.handler` failed (`acestep/core/generation/handler/lora/lifecycle.py` L131 imports lycoris).
- **fp16 LoRA training patch.** `src/omnimix/patches/videox_train_lora_fp16.py` wraps `peft.inject_adapter_in_model` so that injected trainable LoRA weights are upcast to fp32, then runs the unmodified `scripts/wan2.2_fun/train_lora.py` with `runpy` (§ Corrections item 11). Launch it as the script given to `accelerate launch` (see `scripts/smoke_lora.sh`).
- **Prompt cache.** `src/omnimix/patches/videox_t5_cache.py` encodes prompts once with an fp32 umT5 (via the pipeline's own `_get_t5_prompt_embeds`), memoises `pipeline._get_t5_prompt_embeds` and swaps the encoder for a stub whose `.dtype` is fp16, so latents/autocast stay fp16 (pipeline L538, L703) and the 11 GB encoder is off the GPU during sampling.
- **Measured (results/smoke/bridge.json):** 33 frames × 480×832, 30 Flow steps, CFG 6.0, fp16 DiT+VAE, SDPA efficient backend: 50.45 s sampling (1.68 s/step), `max_memory_allocated` 15.68 GiB during sampling; fp32 umT5 on GPU peaks at 21.47 GiB (143 s incl. load); no NaN/Inf, no black frames; PSNR first frame vs start image 55.2 dB, last frame vs end image 28.6 dB (consistent with Corrections item 12: the end frame is only a soft condition in the 5B pipeline).
- **decord** is not installed (no cp313 wheel needed): `videox_fun/data/dataset_image_video.py` falls back to PyAV (`AVVideoReader`), which prints a warning.
