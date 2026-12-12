# OmniMix main environment (T01). Usage: source env/activate.sh
# Activates $PROJ/.venv (Python 3.13, torch 2.6.0+cu124) and exports the cache/tmp variables of scripts/run_task.sh.
# ACE-Step-1.5 and VideoX-Fun are used from source (src/third_party) via PYTHONPATH; nothing is installed from them.
export PROJ="${PROJ:-/cluster/vol1/radutv/omni_records}"
export HF_HOME="$PROJ/cache/hf" PIP_CACHE_DIR="$PROJ/cache/pip" TORCH_HOME="$PROJ/cache/torch" \
       XDG_CACHE_HOME="$PROJ/cache/xdg" TMPDIR="$PROJ/tmp" MPLCONFIGDIR="$PROJ/cache/xdg/mpl" \
       CUDA_CACHE_PATH="$PROJ/cache/nv" UV_CACHE_DIR="$PROJ/cache/uv" NUMBA_CACHE_DIR="$PROJ/cache/numba" \
       TRITON_CACHE_DIR="$PROJ/cache/triton" MODELSCOPE_CACHE="$PROJ/cache/modelscope"
export HF_HUB_DISABLE_XET=1 CUDA_DEVICE_ORDER=PCI_BUS_ID PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
       PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
# V100 (sm_70): force PyTorch SDPA inside VideoX-Fun (default would try FlashAttention).
export VIDEOX_ATTENTION_TYPE=SDPA
# ACE-Step-1.5 (ca1e85fe): ACESTEP_USE_FLASH_ATTENTION is read only by its API/server entry points (default true);
# the Python API takes use_flash_attention=False instead. On sm_70 it picks fp16 + eager attention itself
# (docs/STACK_NOTES.md 2.5). ACESTEP_DTYPE is not read anywhere.
export ACESTEP_USE_FLASH_ATTENTION=0
# CPU thread cap (CLAUDE.md: at most 32 workers unless a brief says otherwise).
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-16}"
mkdir -p "$HF_HOME" "$PIP_CACHE_DIR" "$TORCH_HOME" "$XDG_CACHE_HOME" "$TMPDIR" "$MPLCONFIGDIR" "$CUDA_CACHE_PATH" \
         "$NUMBA_CACHE_DIR" "$TRITON_CACHE_DIR" "$MODELSCOPE_CACHE" 2>/dev/null
_om_tp="$PROJ/src/third_party"
export PYTHONPATH="$_om_tp/VideoX-Fun:$_om_tp/ACE-Step-1.5${PYTHONPATH:+:$PYTHONPATH}"
unset _om_tp
# shellcheck disable=SC1091
source "$PROJ/.venv/bin/activate"
