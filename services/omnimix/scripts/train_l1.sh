#!/usr/bin/env bash
# L1: Wan2.2-Fun-5B-InP bridge LoRA, 6-process DDP on GPUs 0-5, fp16 AMP (task T03).
#
# Run from anywhere, no arguments:  bash scripts/train_l1.sh
# - Always uses CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 (6 processes), regardless of the caller.
# - VideoX-Fun scripts/wan2.2_fun/train_lora.py (unmodified) through src/omnimix/patches/videox_l1_train.py:
#   fp32 LoRA master weights, cached fp32 umT5 embeddings (no T5 on the GPUs), bridge-biased inpaint
#   masks (OMX_BRIDGE_P of samples keep exactly the first+last frame), JSONL step log, VAE timing,
#   wall-clock guard with a final checkpoint, resume fix.
# - Resumable: --save_state, checkpoint every 250 steps (keep 5), --resume_from_checkpoint latest.
#   Incomplete checkpoint dirs (no LoRA file / optimizer) are moved to trash/ before launch.
# - Output/logs: runs/L1/ (train.log, steps_rank<r>.jsonl, mask_stats/, summary.json, checkpoint-*/).
# Overrides (dry runs only): OMX_L1_OUT, OMX_L1_MAX_STEPS, OMX_L1_CKPT_STEPS, OMX_L1_GUARD_S,
#   OMX_L1_STOP_AT_STEP, OMX_L1_META, OMX_L1_T5_CACHE, OMX_BRIDGE_P.
set -uo pipefail
PROJ=/cluster/vol1/radutv/omni_records
cd "$PROJ" || exit 1
# shellcheck disable=SC1091
source "$PROJ/env/activate.sh"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 VIDEOX_ATTENTION_TYPE=SDPA
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1

T_START=$(date +%s)
OUT="${OMX_L1_OUT:-$PROJ/runs/L1}"
# T03 dry run (tmp/l1_dry/summary.json): median 5.60 s/step + ~30 s per checkpoint save + ~90 s load
# -> 2,300 steps = ~3.7 h, inside the 3 h 55 min guard (reports/T03_video_lora.md).
MAX_STEPS="${OMX_L1_MAX_STEPS:-2300}"
CKPT_STEPS="${OMX_L1_CKPT_STEPS:-250}"
GUARD_S="${OMX_L1_GUARD_S:-14100}"          # 3 h 55 min of wall clock from launcher start, then save + stop
HARD_S=$(( GUARD_S + 900 ))                  # outer kill if the guard itself hangs (batch slot is 4 h 15 min)
META="${OMX_L1_META:-$PROJ/data/v1/metadata_train.json}"
T5_CACHE="${OMX_L1_T5_CACHE:-$PROJ/data/v1/text_emb/cache.pt}"
MODEL_DIR="$PROJ/models/alibaba-pai__Wan2.2-Fun-5B-InP"
VX="$PROJ/src/third_party/VideoX-Fun"
mkdir -p "$OUT"
LOG="$OUT/train.log"
echo "=== train_l1.sh start $(date -Is) out=$OUT max_steps=$MAX_STEPS ckpt=$CKPT_STEPS guard_s=$GUARD_S" | tee -a "$LOG"

# ---- GPU check (CLAUDE.md rule 3): report foreign processes; never touch them -------------------
nvidia-smi --query-compute-apps=gpu_bus_id,pid,used_memory --format=csv,noheader >> "$LOG" 2>&1
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader -i 0,1,2,3,4,5 | tee -a "$LOG"

# ---- filter metadata to clips that exist and captions that are cached ----------------------------
python - "$META" "$T5_CACHE" "$OUT/metadata_train_used.json" <<'PY' 2>&1 | tee -a "$LOG"
import json, os, sys, torch
meta, cache, out = sys.argv[1:]
rows = json.load(open(meta))
caps = set(torch.load(cache, map_location="cpu", weights_only=False)["entries"].keys())
keep = [r for r in rows if r["text"] in caps and os.path.exists(r["file_path"])]
json.dump(keep, open(out + ".tmp", "w")); os.replace(out + ".tmp", out)
print(f"metadata: {len(rows)} rows, {len(keep)} usable (clip exists + caption cached)")
sys.exit(0 if keep else 2)
PY
[[ ${PIPESTATUS[0]} -eq 0 ]] || { echo "no usable training rows; abort" | tee -a "$LOG"; exit 2; }

# ---- move incomplete checkpoints out of the way (a kill during save) ------------------------------
for d in "$OUT"/checkpoint-*; do
  [[ -d "$d" ]] || continue
  if [[ ! -s "$d/lora_diffusion_pytorch_model.safetensors" || ! -s "$d/optimizer.bin" ]]; then
    mkdir -p "$PROJ/trash/L1_bad_ckpt"
    echo "incomplete checkpoint $d -> trash" | tee -a "$LOG"
    mv "$d" "$PROJ/trash/L1_bad_ckpt/$(basename "$OUT")_$(basename "$d")_$(date +%s)"
  fi
done

export OMX_LOG_DIR="$OUT" OMX_OUTPUT_DIR="$OUT" OMX_T5_CACHE="$T5_CACHE"
export OMX_BRIDGE_P="${OMX_BRIDGE_P:-0.70}"
export OMX_DEADLINE_EPOCH=$(( T_START + GUARD_S ))
export OMX_STOP_AT_STEP="${OMX_L1_STOP_AT_STEP:-$MAX_STEPS}"   # guard saves + stops exactly at max steps
PORT=$(( 29500 + RANDOM % 400 ))

cd "$VX" || exit 1
timeout --kill-after=60 "$HARD_S" python -m accelerate.commands.launch \
  --multi_gpu --num_processes 6 --num_machines 1 --mixed_precision fp16 --dynamo_backend no \
  --main_process_port "$PORT" \
  "$PROJ/src/omnimix/patches/videox_l1_train.py" scripts/wan2.2_fun/train_lora.py \
  --config_path=config/wan2.2/wan_civitai_5b.yaml \
  --pretrained_model_name_or_path="$MODEL_DIR" \
  --train_data_dir="$PROJ" \
  --train_data_meta="$OUT/metadata_train_used.json" \
  --image_sample_size=832 --video_sample_size=832 --token_sample_size=480 \
  --fix_sample_size 480 832 \
  --video_sample_stride=1 --video_sample_n_frames=33 \
  --train_batch_size=1 --video_repeat=1 --gradient_accumulation_steps=1 --dataloader_num_workers=2 \
  --max_train_steps="$MAX_STEPS" --checkpointing_steps="$CKPT_STEPS" --checkpoints_total_limit=5 \
  --save_state --resume_from_checkpoint=latest \
  --learning_rate=1e-04 --lr_scheduler=constant_with_warmup --lr_warmup_steps=100 --seed=42 \
  --output_dir="$OUT" \
  --gradient_checkpointing --mixed_precision=fp16 \
  --adam_weight_decay=3e-2 --adam_epsilon=1e-10 --vae_mini_batch=1 --max_grad_norm=0.05 \
  --enable_bucket --uniform_sampling \
  --train_mode=inpaint --boundary_type=full \
  --rank=32 --network_alpha=16 --target_name="q,k,v,o,ffn.0,ffn.2" --use_peft_lora \
  >> "$LOG" 2>&1
RC=$?
cd "$PROJ" || exit 1
echo "=== train_lora exit $RC at $(date -Is) ($(( $(date +%s) - T_START )) s)" | tee -a "$LOG"
python scripts/v1/l1_summary.py "$OUT" --budget-s "$GUARD_S" --ckpt-every "$CKPT_STEPS" 2>&1 | tail -n 30 | tee -a "$LOG"
exit $RC
