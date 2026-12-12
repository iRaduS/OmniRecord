#!/usr/bin/env bash
# T01 smoke test: VideoX-Fun LoRA training of Wan2.2-Fun-5B-InP on ONE V100, a few steps, fp16.
#
# Runs src/third_party/VideoX-Fun/scripts/wan2.2_fun/train_lora.py (unmodified; wrapped by
# src/omnimix/patches/videox_train_lora_fp16.py so the PEFT LoRA weights are fp32 master
# weights - upstream casts them to fp16, which breaks the fp16 GradScaler) through
# `accelerate launch --num_processes 1 --mixed_precision fp16` with the 5B config
# (config/wan2.2/wan_civitai_5b.yaml, --boundary_type full), --train_mode inpaint,
# PEFT LoRA rank 32 on q,k,v,o,ffn.0,ffn.2, gradient checkpointing, --low_vram, fixed
# 480x832 x 33 frames, on 2 tiny synthetic clips that this script creates with ffmpeg.
# Writes results/smoke/lora.json (status, seconds, per-step losses from TensorBoard,
# peak GPU memory sampled with nvidia-smi, LoRA file) and keeps the LoRA in
# results/smoke/lora_run/. Exit: 0 ok, 1 failed, 2 weights missing.
set -uo pipefail

PROJ="${PROJ:-/cluster/vol1/radutv/omni_records}"
MODEL_DIR="$PROJ/models/alibaba-pai__Wan2.2-Fun-5B-InP"
STEPS=3
RANK=32
ALPHA=16
FRAMES=33
HEIGHT=480
WIDTH=832
TIMEOUT_S=1500
OUT_DIR="$PROJ/results/smoke"
DATA_DIR="$PROJ/data/derived/smoke/lora_clips"
LOW_VRAM=1

usage() {
  cat <<EOF
usage: scripts/smoke_lora.sh [options]
  --model-dir DIR    Wan2.2-Fun-5B-InP snapshot (default: $MODEL_DIR)
  --steps N          optimisation steps (default: $STEPS; brief: 2-5)
  --rank R           LoRA rank (default: $RANK), --alpha A network_alpha (default: $ALPHA)
  --frames F         frames per sample, 4k+1 (default: $FRAMES)
  --height H --width W   fixed sample size in px (default: ${HEIGHT}x${WIDTH})
  --no-low-vram      keep VAE and umT5 on the GPU (default: --low_vram, both on CPU between uses)
  --timeout-s S      hard timeout for the training process (default: $TIMEOUT_S)
  --out-dir DIR      results dir (default: $OUT_DIR); run dir is <out-dir>/lora_run
  --data-dir DIR     where the 2 synthetic clips + metadata.json are created (default: $DATA_DIR)
  -h, --help         this help
Requires: source env/activate.sh (or it is sourced automatically), GPU from CUDA_VISIBLE_DEVICES.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model-dir) MODEL_DIR="$2"; shift 2;;
    --steps) STEPS="$2"; shift 2;;
    --rank) RANK="$2"; shift 2;;
    --alpha) ALPHA="$2"; shift 2;;
    --frames) FRAMES="$2"; shift 2;;
    --height) HEIGHT="$2"; shift 2;;
    --width) WIDTH="$2"; shift 2;;
    --no-low-vram) LOW_VRAM=0; shift;;
    --timeout-s) TIMEOUT_S="$2"; shift 2;;
    --out-dir) OUT_DIR="$2"; shift 2;;
    --data-dir) DATA_DIR="$2"; shift 2;;
    -h|--help) usage; exit 0;;
    *) echo "unknown option $1" >&2; usage >&2; exit 64;;
  esac
done

# shellcheck disable=SC1091
[[ -n "${VIRTUAL_ENV:-}" && "${VIRTUAL_ENV}" == "$PROJ/.venv" ]] || source "$PROJ/env/activate.sh"
VX="$PROJ/src/third_party/VideoX-Fun"
RUN_DIR="$OUT_DIR/lora_run"
JSON="$OUT_DIR/lora.json"
LOG="$OUT_DIR/lora_train.log"
mkdir -p "$OUT_DIR"

# ---- weights present? --------------------------------------------------------------------------
missing=()
for f in config.json diffusion_pytorch_model.safetensors Wan2.2_VAE.pth models_t5_umt5-xxl-enc-bf16.pth \
         google/umt5-xxl/tokenizer_config.json google/umt5-xxl/spiece.model; do
  [[ -f "$MODEL_DIR/$f" ]] || missing+=("$f")
done
if [[ ${#missing[@]} -gt 0 ]] || compgen -G "$MODEL_DIR/.cache/huggingface/download/*.incomplete" >/dev/null; then
  printf '{"smoke":"lora","status":"skipped_missing_weights","model_dir":"%s","missing":"%s"}\n' \
    "$MODEL_DIR" "${missing[*]:-incomplete download}" | tee "$JSON"
  exit 2
fi

# ---- 2 tiny synthetic clips (3.0 s, 24 fps, WIDTHxHEIGHT, H.264) + metadata ------------------
mkdir -p "$DATA_DIR/train"
if [[ ! -s "$DATA_DIR/metadata.json" ]]; then
  ffmpeg -nostdin -loglevel error -y -f lavfi -i "testsrc2=size=${WIDTH}x${HEIGHT}:rate=24:duration=3" \
    -c:v libx264 -pix_fmt yuv420p -crf 18 "$DATA_DIR/train/clip_a.mp4" || exit 1
  ffmpeg -nostdin -loglevel error -y -f lavfi -i "mandelbrot=size=${WIDTH}x${HEIGHT}:rate=24" -t 3 \
    -c:v libx264 -pix_fmt yuv420p -crf 18 "$DATA_DIR/train/clip_b.mp4" || exit 1
  cat > "$DATA_DIR/metadata.json" <<EOF
[
  {"file_path": "train/clip_a.mp4", "text": "a colourful animated test pattern with moving shapes", "type": "video", "width": $WIDTH, "height": $HEIGHT},
  {"file_path": "train/clip_b.mp4", "text": "a slowly zooming colourful fractal", "type": "video", "width": $WIDTH, "height": $HEIGHT}
]
EOF
fi

# ---- peak GPU memory sampler (our own child; stopped below) ---------------------------------------
GPU_IDX="${CUDA_VISIBLE_DEVICES%%,*}"
MEMLOG="$OUT_DIR/lora_gpu_mem.csv"
: > "$MEMLOG"
( while true; do nvidia-smi --id="$GPU_IDX" --query-gpu=memory.used --format=csv,noheader,nounits >> "$MEMLOG" 2>/dev/null; sleep 2; done ) &
SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null' EXIT

LOWV=(); [[ "$LOW_VRAM" == 1 ]] && LOWV=(--low_vram)
# accelerate CLI if installed, else the same launcher as a module
if command -v accelerate >/dev/null 2>&1; then ACCEL=(accelerate launch); else ACCEL=(python -m accelerate.commands.launch); fi
mkdir -p "$RUN_DIR"
T0=$(date +%s.%N)
cd "$VX" || exit 1
timeout --kill-after=30 "$TIMEOUT_S" "${ACCEL[@]}" --num_processes 1 --num_machines 1 --mixed_precision fp16 \
  --dynamo_backend no "$PROJ/src/omnimix/patches/videox_train_lora_fp16.py" scripts/wan2.2_fun/train_lora.py \
  --config_path=config/wan2.2/wan_civitai_5b.yaml \
  --pretrained_model_name_or_path="$MODEL_DIR" \
  --train_data_dir="$DATA_DIR" \
  --train_data_meta="$DATA_DIR/metadata.json" \
  --image_sample_size="$WIDTH" --video_sample_size="$WIDTH" --token_sample_size="$HEIGHT" \
  --fix_sample_size "$HEIGHT" "$WIDTH" \
  --video_sample_stride=1 --video_sample_n_frames="$FRAMES" \
  --train_batch_size=1 --video_repeat=1 --gradient_accumulation_steps=1 --dataloader_num_workers=2 \
  --max_train_steps="$STEPS" --checkpointing_steps=100000 --learning_rate=1e-04 --seed=42 \
  --output_dir="$RUN_DIR" \
  --gradient_checkpointing --mixed_precision=fp16 \
  --adam_weight_decay=3e-2 --adam_epsilon=1e-10 --vae_mini_batch=1 --max_grad_norm=0.05 \
  --enable_bucket --uniform_sampling \
  --train_mode=inpaint --boundary_type=full \
  --rank="$RANK" --network_alpha="$ALPHA" --target_name="q,k,v,o,ffn.0,ffn.2" --use_peft_lora \
  "${LOWV[@]}" > "$LOG" 2>&1
RC=$?
cd "$PROJ" || exit 1
T1=$(date +%s.%N)
kill $SAMPLER 2>/dev/null; wait $SAMPLER 2>/dev/null

python - "$RC" "$T0" "$T1" "$RUN_DIR" "$MEMLOG" "$LOG" "$JSON" "$STEPS" "$RANK" "$ALPHA" "$FRAMES" "$HEIGHT" "$WIDTH" "$LOW_VRAM" <<'PY'
import glob, json, math, os, sys
rc, t0, t1, run_dir, memlog, log, out, steps, rank, alpha, frames, h, w, lowv = sys.argv[1:]
res = {"smoke": "lora", "returncode": int(rc), "seconds": round(float(t1) - float(t0), 1),
       "config": {"steps": int(steps), "rank": int(rank), "network_alpha": int(alpha), "frames": int(frames),
                  "height": int(h), "width": int(w), "low_vram": lowv == "1", "mixed_precision": "fp16",
                  "gradient_checkpointing": True, "train_mode": "inpaint", "boundary_type": "full",
                  "target_name": "q,k,v,o,ffn.0,ffn.2", "use_peft_lora": True},
       "train_log": os.path.relpath(log, os.environ.get("PROJ", "/"))}
losses = []
try:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    for ev in sorted(glob.glob(os.path.join(run_dir, "**", "events.out.tfevents.*"), recursive=True)):
        acc = EventAccumulator(ev); acc.Reload()
        if "train_loss" in acc.Tags().get("scalars", []):
            losses += [{"step": e.step, "train_loss": e.value} for e in acc.Scalars("train_loss")]
except Exception as e:
    res["loss_read_error"] = repr(e)
res["losses"] = losses
loras = sorted(glob.glob(os.path.join(run_dir, "checkpoint-*.safetensors")))
res["lora_files"] = [os.path.relpath(p, os.environ.get("PROJ", "/")) for p in loras]
if loras:
    try:
        from safetensors import safe_open
        with safe_open(loras[0], "pt") as f:
            keys = list(f.keys())
            dts = sorted({str(f.get_slice(k).get_dtype()) for k in keys})
        res["lora_tensors"] = len(keys); res["lora_dtypes"] = dts
        res["lora_bytes"] = os.path.getsize(loras[0])
    except Exception as e:
        res["lora_inspect_error"] = repr(e)
try:
    mem = [int(x) for x in open(memlog).read().split() if x.strip().isdigit()]
    res["gpu_mem_used_peak_mib"] = max(mem) if mem else None
except Exception:
    res["gpu_mem_used_peak_mib"] = None
finite = bool(losses) and all(math.isfinite(l["train_loss"]) for l in losses)
res["losses_finite"] = finite
res["status"] = "ok" if (int(rc) == 0 and loras and finite and len(losses) >= int(steps)) else "failed"
if res["status"] != "ok":
    try:
        res["log_tail"] = open(log, errors="replace").read()[-3000:]
    except Exception:
        pass
json.dump(res, open(out, "w"), indent=2)
print(json.dumps({k: v for k, v in res.items() if k != "log_tail"}, indent=2))
sys.exit(0 if res["status"] == "ok" else 1)
PY
