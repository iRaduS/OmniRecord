# OmniMix on 8x Tesla V100 32 GB: training and inference stack note

Status: checked 11 Dec 2026. Hardware assumption: 8x Tesla V100 32 GB, Volta (compute capability 7.0, `sm_70`), PCIe Gen3, no NVLink.

All memory and time figures in this note are **analytic estimates** from [omnimix_vram_estimator.py]({{artifact:708ff8bd-33f5-4884-8b99-35b588029100}}). None were measured on V100 hardware. Section 10 lists the tests that should replace them with measurements.

Companion files:
- [omnimix_v100_compat.csv]({{artifact:bf3821b8-26e8-46e6-9718-ab37da2d7fcd}}): 32 compatibility rows, each with sources and a verification tag.
- [omnimix_vram_estimator.py]({{artifact:708ff8bd-33f5-4884-8b99-35b588029100}}): estimator script (standard library + numpy); every assumption is in its header.
- [omnimix_vram_estimates.csv]({{artifact:06b9da71-50e0-4e75-a316-2b7fbc7bffe3}}): 2,800 configurations (2,560 training, 240 inference).
- [omnimix_vram_sanity_checks.csv]({{artifact:4bd9d479-64b3-4709-9ae9-4395bb5a5b8d}}): estimator vs nine published memory figures.

## 1. Bottom line

1. **Pin the stack to CUDA 12.x and PyTorch 2.14.** PyTorch 2.15.0 (28 Oct 2026) ships only `cu132`/`cu134` wheels, which need Turing (`sm_75`) or newer. Its release notes tell Maxwell, Pascal and Volta users to stay on 2.14. Since 2.11, the `cu126` wheels are the only prebuilt line with `sm_70`, because newer cuDNN releases (≥ 9.15.1) are incompatible with Volta.
2. **Use fp16, never bf16.** Volta has no bf16 tensor cores. `torch.cuda.is_bf16_supported()` still returns True on V100 because it counts emulation, so any library that auto-selects bf16 runs at roughly fp32 speed or slower.
3. **The only fused attention kernel is PyTorch SDPA's memory-efficient backend.** The flash and cuDNN SDPA backends need `sm80`+. FlashAttention 1/2/3/4 do not support Volta. xformers dropped V100 in 0.0.31, and its kernels now live in `mslk`, which is compiled for `sm80`+ only.
4. **Triton runs on V100, but `tl.dot` does not use tensor cores there.** Triton 3.8.0 (the version torch 2.14 pins) and 3.9.0 both list CC 8.0+ as supported and, below CC 8.0, lower `tl.dot` to CUDA-core FMA. Consequences:
   - Triton GEMM kernels lose about 8x of peak throughput.
   - Triton-based linear-attention/hybrid kernels (flash-linear-attention, possibly VLX-Decide-2B's hybrid backbone) are a speed and correctness risk.
   - vLLM's last V100 line falls back to Triton attention.
5. **Prefer data-parallel LoRA; the PCIe bus decides this.** Replicated-weight DDP LoRA with per-block activation checkpointing covers 1.3B-5B backbones up to 480p/81f, and 8B up to 480p/49f (r16).
   - QLoRA-DDP covers 8B/14B at moderate lengths.
   - ZeRO-3/FSDP is a last resort over PCIe: for a frozen 14B base it moves ~74 GB per GPU per step, versus ~0.5 GB of LoRA gradients for DDP.
6. **Video-bridge generator:** prototype on **CogVideoX-2B**, the only video DiT found that was trained natively in FP16 (Apache-2.0 weights). The alternative is **Wan2.1-T2V-1.3B** (Apache-2.0; third-party reports show clean fp16 at 1.3B). HunyuanVideo and LTX-2.x in fp16 have documented black-video/NaN failures.
7. **Compute, not memory, is the binding constraint.** Estimated LoRA step time per sample at 480p/33f (14,040 tokens):
   - 1.3B: 6.7-10.7 s.
   - 14B QLoRA: 56-89 s.

   One 33-frame 480p bridge from a 1.3B DiT costs about 2.8-4.4 min per GPU at 50 CFG steps. Fine-tuning should therefore stay at ≤ 5B and ≤ 480p/33f.

## 2. Pinned software baseline (validate with test T1)

| layer | choice | reason (sources in the compatibility CSV) |
|---|---|---|
| driver / CUDA userland | CUDA 12.x (12.6 wheels), driver supporting CUDA 12 | CUDA 13.x supports Turing+ only |
| PyTorch | `torch==2.14.x` from `https://download.pytorch.org/whl/cu126` | last prebuilt line with `sm_70`; 2.15 drops cu126 |
| Triton | 3.8.0 (pinned by torch 2.14) | Inductor's gate accepts CC ≥ 7.0; README says CC 8.0+; `tl.dot` falls back to FMA below CC 8.0; use for pointwise/reduction fusion only |
| bitsandbytes | 0.51.0 | NF4/FP4 and 8-bit optimizers need CC 6.0+; CUDA 12.x Linux builds include `sm70`; CUDA 13 builds do not |
| PEFT | 0.22.0 | adapters auto-promoted to fp32 (`autocast_adapter_dtype=True`) |
| diffusers | 0.43.0 | Wan transformer keeps norms/modulation/RoPE in fp32 |
| DeepSpeed | 0.20.3, ops JIT-built with `TORCH_CUDA_ARCH_LIST="7.0"` | fp16 dynamic loss scaling documented; V100 CI removed upstream in v0.18.3/v0.18.5, so validate locally |
| do not install | flash-attn (any), xformers ≥ 0.0.31 / mslk, SGLang, torchao float8 | no `sm_70` kernels / CUDA 13 only / CC 8.9+ |
| optional separate env | `vllm==0.19.1` + `torch==2.10.0`, `--dtype half` | last vLLM whose docs list CC 7.0; no further updates |

Compatibility of PEFT 0.22 / diffusers 0.43 / DeepSpeed 0.20.3 with torch 2.14 is assumed, not tested (test T1).

## 3. Precision policy

- **Frozen weights:** fp16.
- **Trainable parameters** (LoRA A/B, planner, coupling adapters): fp32 master copies, forward under `torch.autocast("cuda", dtype=torch.float16)`.
- **Loss scaling:** dynamic in every setup:
  - DDP: `torch.amp.GradScaler`.
  - FSDP2: `torch.amp.GradScaler` on DTensor grads (upstream test `test_fully_shard_grad_scaler.py`).
  - FSDP1: `ShardedGradScaler`.
  - DeepSpeed: `"fp16": {"enabled": true, "loss_scale": 0, "initial_scale_power": 16}`.
- `GradScaler.unscale_` raises `Attempting to unscale FP16 gradients` if trainable parameters are fp16, so keep PEFT's default fp32 adapters.
- **Set every dtype explicitly** (`torch_dtype`, `bnb_4bit_compute_dtype`, vLLM `--dtype half`). Never use `dtype="auto"`, and never branch on `torch.cuda.is_bf16_supported()`, which is True on V100 via emulation.
- **fp32 islands:** norms, timestep embedding, adaLN modulation, RoPE, residual accumulation, losses.
  - Autocast already runs `softmax` and `layer_norm` in fp32: both are on the "CUDA ops that can autocast to float32" list in the PyTorch 2.14 AMP docs.
  - `rms_norm` is **not** on that list, so RMSNorm must upcast explicitly. diffusers issue #15281 is exactly this failure (LTX-2.3 all-NaN video in fp16).
- **Overflow audit before training any bf16-trained checkpoint in fp16:**
  - Forward hooks log max|x| per module on a calibration batch.
  - Any module above ~3e4 (about half the fp16 maximum of 65,504) goes to fp32.
  - Clamping to ±65,504, as diffusers' Flux blocks do, is the last resort.
- **Text encoders that overflow in fp16** (T5/umT5 family; unverified for umT5): run once per prompt in fp32 or on CPU and cache the embeddings. OmniMix conditioning is mostly planner tokens, so this is cheap.

## 4. Attention backend

- Wrap every transformer forward in `with torch.nn.attention.sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):`. This turns a silent fall-back to the O(N²) MATH kernel into an error.
  - For scale: one 32,760-token score matrix is 2.1 GB per head in fp16.
- PyTorch 2.14 `sdp_utils.cpp` gates:
  - flash: `[sm80, sm121]`.
  - cuDNN: `[sm80, sm121]`.
  - memory-efficient: `[sm50, sm121]`, with only fp16/fp32 below `sm80`, plus head-dim alignment rules.
- Head dims used here (64, 128) are within limits.
- The planner's beat-grid sequences (hundreds to a few thousand tokens) make attention cost negligible there. Video DiTs at 720p/81f (75,600 tokens) are attention-dominated: attention forward ≈ 2.2x the dense forward for the 14B config.
- A community FlashAttention-2 port for V100 (`ai-bond/flash-attention-v100`) claims 1.57x forward / 1.03x backward vs PyTorch on one shape. This is unverified third-party code; benchmark it only after a correctness and licence review.

## 5. Sharding strategy per model size (training)

Fastest configuration that fits with 15% headroom, preferring DDP-LoRA, then DDP-QLoRA, then ZeRO-3-LoRA, then ZeRO-3 + Ulysses-8. LoRA rank 16 on q/k/v/o (self + cross) and both FFN linears. One sample per GPU. Per-GPU estimate; throughput range for the whole 8-GPU node is pessimistic-optimistic, V100 PCIe.

Wan-style tokenisation (4x8x8 VAE, 1x2x2 patches):

| backbone | 480p 17f (7,800 tok) | 480p 33f (14,040 tok) | 480p 81f (32,760 tok) | 720p 33f (32,400 tok) | 720p 81f (75,600 tok) |
|---|---|---|---|---|---|
| 1.3B | DDP LoRA (ckpt off); 25.9 GiB; 8195-13170 samples/h | DDP LoRA (ckpt on); 6.7 GiB; 2690-4310 samples/h | DDP LoRA (ckpt on); 10.5 GiB; 700-1120 samples/h | DDP LoRA (ckpt on); 10.4 GiB; 714-1142 samples/h | DDP LoRA (ckpt on); 19.1 GiB; 160-256 samples/h |
| 2B | DDP LoRA (ckpt on); 7.2 GiB; 4329-6943 samples/h | DDP LoRA (ckpt on); 8.7 GiB; 1940-3108 samples/h | DDP LoRA (ckpt on); 13.2 GiB; 526-841 samples/h | DDP LoRA (ckpt on); 13.2 GiB; 536-858 samples/h | DDP LoRA (ckpt on); 23.7 GiB; 124-198 samples/h |
| 5B | DDP LoRA (ckpt on); 14.2 GiB; 1962-3146 samples/h | DDP LoRA (ckpt on); 16.6 GiB; 928-1486 samples/h | DDP LoRA (ckpt on); 23.9 GiB; 275-440 samples/h | DDP LoRA (ckpt on); 23.7 GiB; 280-448 samples/h | ZeRO-3+SP8 LoRA (ckpt on); 6.6 GiB; 64-112 samples/h |
| 8B | DDP LoRA (ckpt on); 21.0 GiB; 1261-2021 samples/h | DDP LoRA (ckpt on); 24.1 GiB; 604-967 samples/h | DDP QLoRA (ckpt on); 23.0 GiB; 171-273 samples/h | DDP QLoRA (ckpt on); 22.8 GiB; 174-278 samples/h | ZeRO-3+SP8 LoRA (ckpt on); 8.8 GiB; 44-76 samples/h |
| 14B | DDP QLoRA (ckpt on); 15.8 GiB; 659-1055 samples/h | DDP QLoRA (ckpt on); 20.3 GiB; 324-518 samples/h | ZeRO-3+SP8 LoRA (ckpt on); 8.7 GiB; 87-177 samples/h | ZeRO-3+SP8 LoRA (ckpt on); 8.7 GiB; 88-180 samples/h | ZeRO-3+SP8 LoRA (ckpt on); 12.6 GiB; 27-47 samples/h |

LTX-style tokenisation (8x32x32 VAE, 1x1x1 patches); about 7.5x fewer tokens, so memory is rarely binding:

| backbone | 480p 17f (1,170 tok) | 480p 33f (1,950 tok) | 480p 81f (4,290 tok) | 720p 33f (4,600 tok) | 720p 81f (10,120 tok) |
|---|---|---|---|---|---|
| 1.3B | DDP LoRA (ckpt off); 7.2 GiB; 74468-124061 samples/h | DDP LoRA (ckpt off); 9.4 GiB; 43305-70920 samples/h | DDP LoRA (ckpt off); 16.0 GiB; 17484-28237 samples/h | DDP LoRA (ckpt off); 16.9 GiB; 16100-25983 samples/h | DDP LoRA (ckpt on); 5.9 GiB; 4308-6908 samples/h |
| 2B | DDP LoRA (ckpt off); 8.9 GiB; 50182-82698 samples/h | DDP LoRA (ckpt off); 11.3 GiB; 29281-47658 samples/h | DDP LoRA (ckpt off); 18.5 GiB; 12021-19368 samples/h | DDP LoRA (ckpt off); 19.4 GiB; 11089-17858 samples/h | DDP LoRA (ckpt on); 7.7 GiB; 3059-4903 samples/h |
| 5B | DDP LoRA (ckpt off); 17.3 GiB; 20992-34293 samples/h | DDP LoRA (ckpt off); 21.4 GiB; 12365-20027 samples/h | DDP LoRA (ckpt on); 12.9 GiB; 3942-6332 samples/h | DDP LoRA (ckpt on); 13.0 GiB; 3648-5858 samples/h | DDP LoRA (ckpt on); 15.1 GiB; 1419-2273 samples/h |
| 8B | DDP LoRA (ckpt off); 24.6 GiB; 13288-21612 samples/h | DDP LoRA (ckpt on); 18.0 GiB; 5898-9506 samples/h | DDP LoRA (ckpt on); 19.2 GiB; 2511-4031 samples/h | DDP LoRA (ckpt on); 19.4 GiB; 2326-3732 samples/h | DDP LoRA (ckpt on); 22.1 GiB; 916-1468 samples/h |
| 14B | DDP QLoRA (ckpt off); 21.9 GiB; 6713-10877 samples/h | DDP QLoRA (ckpt on); 11.7 GiB; 2988-4808 samples/h | DDP QLoRA (ckpt on); 13.4 GiB; 1289-2068 samples/h | DDP QLoRA (ckpt on); 13.6 GiB; 1196-1917 samples/h | DDP QLoRA (ckpt on); 17.5 GiB; 484-775 samples/h |

Guidance:
- **1.3B-5B:** DDP LoRA, checkpointing on. Turn it off only when the row says so; this saves the recompute forward, about 25% of FLOPs.
  - At LTX-style token counts, raise the micro-batch: below ~5k tokens per GPU, the FLOPs-based times are optimistic (assumption F6).
- **8B:** DDP LoRA up to 480p/49f; DDP QLoRA at 480p/81f and 720p/33f; FSDP2/ZeRO-3 LoRA at 720p/49f; ZeRO-3 + Ulysses-8 at 720p/81f.
- **14B:** DDP QLoRA up to 480p/49f and 720p/17f; ZeRO-3 + Ulysses-8 beyond (40 heads, divisible by 8).
  - A 14B LoRA run at 720p/81f is estimated at 27-47 samples/h for the whole node. It is not a realistic research loop on this cluster.
- **Ulysses needs `num_heads % sp_degree == 0`** (Wan2.1 README). The 1.3B config has 12 heads, and the Wan README uses ring attention for 1.3B on 8 GPUs. All Ulysses times assume 10 GB/s all-to-all over PCIe, which is unmeasured.
- **Why DDP over ZeRO-3 on PCIe.** Per step:
  - ZeRO-3 all-gathers the frozen base for forward, backward and recompute. For 14B fp16 that is 73.8 GB per GPU, about 7.4 s at the assumed 10 GB/s. ZeRO-3 moves 1.5x the volume of data parallel even for full fine-tuning (ZeRO paper).
  - DDP all-reduces only fp32 LoRA grads: 0.54 GB at r16, 2.15 GB at r64.
- **Offload:** DeepSpeed CPU/NVMe optimizer offload matters only for full fine-tunes; LoRA optimizer state is at most ~5 GiB here (14B, r64). FSDP2 (`fully_shard`, `MixedPrecisionPolicy(param_dtype=float16, reduce_dtype=float32)`) and DeepSpeed ZeRO-3 are interchangeable here; pick one and validate it (test T5).

## 6. QLoRA vs LoRA

- **Default to LoRA on an fp16 base** wherever weights + activations fit replicated with 15% headroom. There is no quantisation error, no dequantisation overhead, and the setup is simpler.
- **Use QLoRA** (bitsandbytes NF4 + double quantisation, blocksize 64, 4.127 bits/param, `bnb_4bit_compute_dtype=torch.float16`) when the fp16 base does not fit replicated. For 14B, weights drop from 26.1 GiB to 7.3 GiB.
  - Under FSDP/ZeRO-3, set `bnb_4bit_quant_storage` to the sharding dtype.
  - The dequantisation overhead is assumed to be +15%; this is unverified.
  - QLoRA quality on video DiTs is unverified. Compare LoRA vs QLoRA on 1.3B/2B, where both fit, before relying on it for 8B/14B.
- **Rank barely moves the memory picture.** 14B attn+ffn LoRA state (18 B/param) is 1.3 GiB at r16 (77 M params) and 5.1 GiB at r64 (307 M). Only 8 of 80 policy cells change between r16 and r64.
- **Not on V100:**
  - LLM.int8() (CC 7.5+ per bitsandbytes docs; Volta has no int8 tensor cores).
  - FP8 / torchao float8 (CC 8.9+).
  - DoRA beyond small models: PEFT documents a larger overhead than LoRA and reported QDoRA issues with ZeRO-2.
- **Never quantise the planner or coupling adapters.** They are trained from scratch and small.

## 7. Inference and serving

Fp16 DiT, CFG (2 passes per step), 50 steps, Wan-style tokens. Each cell gives estimated per-GPU memory and minutes per video (optimistic-pessimistic, V100 PCIe):

| backbone | 480p 17f, 1 GPU | 480p 33f, 1 GPU | 480p 81f, 1 GPU | 720p 81f, 1 GPU | 720p 81f, 8 GPU FSDP+SP8 |
|---|---|---|---|---|---|
| 1.3B | 3.5 GiB (fits); 1.2-1.9 min | 3.9 GiB (fits); 2.8-4.4 min | 5.2 GiB (fits); 10.7-17.1 min | 7.9 GiB (fits); 46.9-75.0 min | 2.1 GiB (fits); 5.9-10.3 min |
| 2B | 4.9 GiB (fits); 1.7-2.7 min | 5.3 GiB (fits); 3.8-6.1 min | 6.7 GiB (fits); 14.2-22.8 min | 9.7 GiB (fits); 60.5-96.7 min | 2.5 GiB (fits); 7.6-13.3 min |
| 5B | 10.8 GiB (fits); 3.8-6.1 min | 11.5 GiB (fits); 8.0-12.9 min | 13.7 GiB (fits); 27.2-43.5 min | 18.6 GiB (fits); 107.2-171.5 min | 4.0 GiB (fits); 13.4-23.9 min |
| 8B | 16.5 GiB (fits); 5.9-9.5 min | 17.3 GiB (fits); 12.4-19.8 min | 19.6 GiB (fits); 40.9-65.4 min | 25.0 GiB (fits); 157.5-251.9 min | 5.1 GiB (fits); 19.7-35.3 min |
| 14B | 27.9 GiB (fits, <15% headroom); 10.1-16.2 min | 28.8 GiB (fits, <15% headroom); 20.9-33.4 min | 31.6 GiB (fits, <15% headroom); 67.5-108.0 min | 38.1 GiB (OOM); 254.5-407.2 min | 7.2 GiB (fits); 31.8-57.2 min |

- **Video bridges** (0.5-2 s means 17-33 frames at 16 fps):
  - A 1.3B DiT at 480p needs 1.2-1.9 min (17f) or 2.8-4.4 min (33f) per bridge per GPU.
  - Run 8 independent bridge jobs, one per GPU.
  - Step-distilled samplers would cut this roughly in proportion to step count; not evaluated.
- **Perception VLMs** (tagger, VLX-Seek up to 10B, VLX-Decide-2B):
  - Default: offline batch inference with HF transformers in the main torch 2.14 env, fp16, SDPA EFFICIENT, one replica per GPU.
  - `vllm==0.19.1` in a separate torch 2.10 env is the throughput fallback. On `sm_70` it allows only fp16/fp32, decoder attention uses `TRITON_ATTN` (Triton, no tensor-core `tl.dot`), and ViT attention uses `TORCH_SDPA`.
  - SGLang 1.0 requires CUDA 13 and FlashInfer (`sm75`+): not an option.
- **VLX-Decide-2B** uses a hybrid backbone. If its non-attention layers rely on Triton/flash-linear-attention kernels, expect FMA-path speed and possible fp16 `tl.dot` errors (Triton issue #4037). Test against an fp32 CPU reference (T6); fallbacks are a PyTorch-native layer implementation or a pure-attention scorer.

## 8. Video-DiT fp16 policy by model

| model | weight licence (README) | fp16 evidence | use on V100 |
|---|---|---|---|
| CogVideoX-2B | Apache-2.0 (transformer + VAE) | trained in FP16; only 2B supports fp16 fine-tuning in the official scripts | primary prototype |
| Wan2.1-T2V-1.3B | Apache-2.0 | bf16-trained. diffusers keeps rope/time_embedder/scale_shift_table/norm1-3 in fp32. Third-party reports of clean fp16: unsloth PR #15147, LPIPS 0.030 vs fp32 | primary prototype, with overflow audit |
| Wan2.1-14B / Wan2.2-5B | Apache-2.0 (Wan2.1 README); Wan2.2 not checked | fp16 unverified. The 14B fp16 black-frame report (musubi-tuner #155) was traced to T5/autocast dtype handling | only after audit; 14B is compute-prohibitive anyway |
| LTX-Video / LTX-2.x | LTX-2.x Community License (weights) | diffusers recommends bf16 transformer. LTX-2.3 fp16 gives all-NaN video unless the connector RMS norm runs in fp32 (#15281) | secondary; patch required |
| HunyuanVideo (13B) | not checked | diffusers recommends bf16 transformer; ComfyUI wrapper maintainer attributes black video to fp16 model precision | not on V100 |
| CogVideoX-5B | CogVideoX License | BF16-trained; fp16 unverified | not recommended |

Mitigation kit for any fp16 DiT:
- fp32 norms, modulation, RoPE and residual stream (`_keep_in_fp32_modules`).
- VAE in fp32 with tiled decode, as diffusers' Wan example does.
- fp32 RMS-norm reductions.
- Optional clamping to ±65,504.
- Per-module max|x| hooks on the first runs.

## 9. Estimator sanity checks

| published case | published (GiB/GB) | estimate (GiB) | discrepancy vs upper value | inside measured bracket |
|---|---|---|---|---|
| CogVideoX-5B LoRA r128 (attn-only), 49x480x720, bf16, grad-ckpt, bs1, 1 GPU ([source](https://github.com/huggingface/finetrainers/blob/v0.0.1/docs/training/cogvideox.md)) | 11.145 to 20.701 | 18.66 | -10% | yes |
| LTX-Video-2B LoRA r128 (self+cross attn), 49x512x768, bf16, grad-ckpt, bs1, 1 GPU ([source](https://github.com/huggingface/finetrainers/blob/v0.0.1/docs/training/ltx_video.md)) | 4.26 to 10.916 | 5.74 | -47% | yes |
| HunyuanVideo-13B LoRA r128, 49x512x768, bf16, grad-ckpt, bs1, 1 GPU ([source](https://github.com/huggingface/finetrainers/blob/v0.0.1/docs/training/hunyuan_video.md)) | 24.83 to 42.387 | 35.62 | -16% | yes |
| CogVideoX-2B LoRA r128 (attn-only), 49x480x720, fp16, DDP ([source](https://github.com/zai-org/CogVideo/blob/main/finetune/README.md)) | 16 | 8.77 | -45% | n/a |
| HunyuanVideo-13B inference 720x1280x129f, bf16, bs1 (DiT only) ([source](https://github.com/Tencent-Hunyuan/HunyuanVideo/blob/main/README.md)) | 60 | 37.22 | -38% | n/a |
| HunyuanVideo-13B inference 720x1280x129f, bf16, bs1 (DiT + resident 8B text encoder) ([source](https://github.com/Tencent-Hunyuan/HunyuanVideo/blob/main/README.md)) | 60 | 52.18 | -13% | n/a |
| HunyuanVideo-13B inference 544x960x129f, bf16, bs1 (DiT only) ([source](https://github.com/Tencent-Hunyuan/HunyuanVideo/blob/main/README.md)) | 45 | 31.71 | -30% | n/a |
| HunyuanVideo-13B inference 544x960x129f, bf16, bs1 (DiT + resident 8B text encoder) ([source](https://github.com/Tencent-Hunyuan/HunyuanVideo/blob/main/README.md)) | 45 | 46.67 | +4% | n/a |
| Wan2.1-T2V-1.3B inference 480x832x81f (offload_model + t5_cpu) ([source](https://github.com/Wan-Video/Wan2.1/blob/main/README.md)) | 8.19 | 5.38 | -34% | n/a |

How to read this:
- **Measured LoRA cases.** All three finetrainers v0.0.1 cases fall inside the measured bracket (memory allocated at rest ≤ estimate ≤ max memory reserved).
- **Estimates run 10-16% under max-reserved** in the >17k-token cases (CogVideoX-5B, HunyuanVideo). The estimator therefore reports `fits_32GB_margin15`, which requires 15% headroom, and the tables above use that flag.
- **LTX-Video's −47%** reflects a reserved figure inflated by cache from latent precomputation: 10.0 GiB was already reserved before training started.
- **Inference cases undershoot** where the published figure includes parts this backbone-only model omits:
  - HunyuanVideo: −38%/−30% DiT-only; −13%/+4% with a resident 8B text encoder (unit GB vs GiB not stated).
  - Wan2.1-1.3B: −34%, since the 81-frame VAE decode is not modelled.
- **Per-video budgets** must add text-encoder and VAE memory, or schedule those stages separately.

## 10. Tests to run on the real cluster before committing

1. **T1 Environment.** Install torch 2.14.x+cu126, bitsandbytes 0.51.0, PEFT 0.22.0, diffusers 0.43.0, DeepSpeed 0.20.3 (`TORCH_CUDA_ARCH_LIST=7.0`). Check that `torch.cuda.get_arch_list()` contains `sm_70`. Record the allocatable memory from `nvidia-smi` (estimator assumes 31.7 GiB).
2. **T2 Topology and NCCL.** Run `nvidia-smi topo -m` (PIX/PXB vs SYS paths, CPU-socket split). Run nccl-tests `all_reduce_perf`, `all_gather_perf`, `alltoall_perf` on 8 GPUs, 1 MB-1 GB. Replace the 10 GB/s assumption.
3. **T3 Kernel throughput.**
   - fp16 vs bf16 `torch.matmul` at 4096³ and 8192³ (expect fp16 well above bf16).
   - SDPA EFFICIENT forward+backward at 7.8k, 33k and 76k tokens, head_dim 128.
   - Derive the real MFU and replace 25-40%.
4. **T4 Backend guard.** Run one DiT block and the VLM under `sdpa_kernel(EFFICIENT_ATTENTION)` with fp16 inputs; confirm there is no error/fallback for every head dim in use.
5. **T5 Mixed precision and sharding.** Inject an inf on one rank under DDP + GradScaler, FSDP2 + `torch.amp.GradScaler`, and DeepSpeed fp16; confirm all ranks skip the step. Compare DDP vs FSDP2/ZeRO-3 throughput for a 5B LoRA at 480p/33f.
6. **T6 Triton.** Check the fp16 Triton matmul tutorial kernel against `torch.matmul` (issue #4037) and time it. Run VLX-Decide-2B's linear-attention/hybrid layers against an fp32 CPU reference.
7. **T7 bitsandbytes.** NF4 `Linear4bit` forward/backward error vs fp16 and its speed. 8-bit AdamW. QLoRA under FSDP2 with `bnb_4bit_quant_storage=torch.float16`.
8. **T8 fp16 audit.** For Wan2.1-1.3B and CogVideoX-2B (and each VLM candidate): one 480p/33f run with max|x| hooks, NaN check, and LPIPS/PSNR vs an fp32 reference.
9. **T9 Memory calibration.** For 1.3B and 5B at 480p, 17/33/81 frames, r16/r64, checkpointing on/off: record `max_memory_allocated`/`max_memory_reserved` and step time. Refit `c_layer`, the fragmentation term and MFU in the estimator.
10. **T10 Sequence parallelism.** Only if ≥ 5B at 720p/81f is needed: measure Ulysses-8 all-to-all step time over PCIe for the 14B config, and ring attention for 12-head models.

## 11. Unverified items and open risks

- Every number in sections 5-7: analytic estimates (MFU 25-40%, 10 GB/s PCIe collectives, 15% QLoRA overhead, 31.7 GiB allocatable, activation coefficients). None measured on V100.
- The bf16 4096³ GEMM figure on V100 (~13.4 ms vs ~1.5 ms fp16) comes from a third-party PR, read via search snippet only.
- fp16 safety of Wan2.1-14B, Wan2.2-5B, umT5 and CogVideoX-5B; numerical correctness of Triton `tl.dot` (FMA path) on `sm_70` in Triton 3.8.
- Whether VLX-Decide-2B's hybrid layers depend on Triton/FLA kernels (model internals not inspected here).
- NCCL's most recent explicit "Volta or newer" statement found is in the 2.28.7-1 notes; the 2.32.x notes were not checked line by line for a change.
- Continued V100 support in future DeepSpeed/PEFT/diffusers releases: upstream V100 CI is gone (DeepSpeed), so regressions may go unnoticed.

## 12. Key sources

- PyTorch release notes: [2.15.0](https://github.com/pytorch/pytorch/releases/tag/v2.15.0), [2.11.0](https://github.com/pytorch/pytorch/releases/tag/v2.11.0); RFCs [#190385](https://github.com/pytorch/pytorch/issues/190385), [#172351](https://github.com/pytorch/pytorch/issues/172351).
- PyTorch 2.14.0 source:
  - [`sdp_utils.cpp`](https://github.com/pytorch/pytorch/blob/v2.14.0/aten/src/ATen/native/transformers/cuda/sdp_utils.cpp)
  - [`torch/cuda/__init__.py`](https://github.com/pytorch/pytorch/blob/v2.14.0/torch/cuda/__init__.py)
  - [`amp.md`](https://github.com/pytorch/pytorch/blob/v2.14.0/docs/source/amp.md)
  - [`test_fully_shard_grad_scaler.py`](https://github.com/pytorch/pytorch/blob/v2.14.0/test/distributed/_composable/fsdp/test_fully_shard_grad_scaler.py)
  - [`device_interface.py`](https://github.com/pytorch/pytorch/blob/v2.14.0/torch/_dynamo/device_interface.py)
- Triton 3.9.0: [README](https://github.com/triton-lang/triton/blob/v3.9.0/README.md), [`AccelerateMatmul.cpp`](https://github.com/triton-lang/triton/blob/v3.9.0/lib/Dialect/TritonGPU/Transforms/AccelerateMatmul.cpp), issue [#4037](https://github.com/triton-lang/triton/issues/4037).
- [bitsandbytes 0.51.0 installation docs](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/0.51.0/docs/source/installation.mdx); [xformers 0.0.31](https://github.com/facebookresearch/xformers/releases/tag/v0.0.31); [MSLK](https://github.com/meta-pytorch/MSLK/blob/main/README.md); [FlashAttention](https://github.com/Dao-AILab/flash-attention/blob/main/README.md).
- vLLM docs [v0.35.0](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/getting_started/installation/gpu.cuda.inc.md) and [v0.19.0](https://github.com/vllm-project/vllm/blob/v0.19.0/docs/getting_started/installation/gpu.cuda.inc.md); [SGLang install](https://github.com/sgl-project/sglang/blob/v1.0.0/docs/docs/get-started/install.mdx).
- [DeepSpeed config docs](https://github.com/deepspeedai/DeepSpeed/blob/v0.20.3/docs/_pages/config-json.md); PEFT [troubleshooting](https://github.com/huggingface/peft/blob/v0.22.0/docs/source/developer_guides/troubleshooting.md) and [DoRA](https://github.com/huggingface/peft/blob/v0.22.0/docs/source/package_reference/lora_variant_dora.md).
- diffusers 0.43.0 [Wan transformer](https://github.com/huggingface/diffusers/blob/v0.43.0/src/diffusers/models/transformers/transformer_wan.py); issues [#15281](https://github.com/huggingface/diffusers/issues/15281), [#15224](https://github.com/huggingface/diffusers/issues/15224).
- Model READMEs: [CogVideo](https://github.com/zai-org/CogVideo/blob/main/README.md), [Wan2.1](https://github.com/Wan-Video/Wan2.1/blob/main/README.md), [HunyuanVideo](https://github.com/Tencent-Hunyuan/HunyuanVideo/blob/main/README.md), [LTX-Video](https://github.com/Lightricks/LTX-Video/blob/main/README.md); finetrainers v0.0.1 [measured memory tables](https://github.com/huggingface/finetrainers/tree/v0.0.1/docs/training).
- [NVIDIA V100 datasheet](https://images.nvidia.com/content/technologies/volta/pdf/tesla-volta-v100-datasheet.pdf); papers: ZeRO ([arXiv 1910.02054](https://arxiv.org/abs/1910.02054)), activation recomputation ([arXiv 2205.05198](https://arxiv.org/abs/2205.05198)), QLoRA ([arXiv 2305.14314](https://arxiv.org/abs/2305.14314)), GPU interconnects ([arXiv 1903.04611](https://arxiv.org/abs/1903.04611)).
