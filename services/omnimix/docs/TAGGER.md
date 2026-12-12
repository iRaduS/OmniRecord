# Clip tagger hook (T07) — `src/omnimix/tagger.py`

For session T10 / the pipeline (`src/omnimix/pipeline/tagging.py` already calls it). The pipeline itself was
not edited by T07.

## API
```python
from omnimix.tagger import tag_clips, unload
tags = tag_clips(paths, mode="siglip" | "base" | "lora", lora=None, batch_size=4, device=None)  # list[dict]
unload()   # frees every resident model (SigLIP and/or Qwen3-VL); the pipeline calls it after tagging
```
- One dict per input path, same order. Keys (`omnimix.tagger.FIELDS`):
  `scene` (∈ `captions.SCENES`: crowd, stage, dj_booth, closeup_performer, drone_aerial, pyro, lasers_lights,
  confetti, backstage, landscape), `tod` (∈ `captions.TIMES`: day, sunset, night), `camera`
  (∈ `captions.CAMERAS`: handheld, gimbal, drone, static), `performer`, `crowd` (bool), `energy`
  (low|mid|high), `pyro`, `lasers`, `confetti` (bool), `blur`, `overexposed`, `shake` (bool),
  plus `_source` (mode used for that clip), `_valid` (VLM JSON complete and legal) and, for VLM modes, `_raw`.
- `scene`/`tod`/`camera` use the captions vocabulary, so `pipeline/tagging.py` can map them straight to cached
  umT5 bridge captions.
- Per-clip fallback: if the VLM output is not valid JSON, missing fields come from SigLIP and
  `_source = "<mode>+siglip"`.

## Modes
| mode | model | needs | notes |
|---|---|---|---|
| `siglip` | SigLIP 2 so400m zero-shot on 3 frames (first/middle/last) | `models/google__siglip2-so400m-patch16-384` | always available; the fallback. T03 vocabulary + prompt sets `EXTRA_CONCEPTS` for the other fields. T03's motion-based "static" camera rule is not applied (no motion metric for arbitrary clips). |
| `base` | Qwen3-VL-8B-Instruct zero-shot, fixed prompt `tagger.PROMPT`, greedy | `models/Qwen__Qwen3-VL-8B-Instruct`, ~18 GiB fp16 (peak ~21 GiB at batch 12) | 4 frames per clip, ≤ 640 visual tokens (598 for 832×480) |
| `lora` | `base` + PEFT LoRA | `runs/tagger/{final,best,checkpoint-N}` (or `lora=` / `$OMX_TAGGER_CKPT`) | raises `FileNotFoundError` if no adapter exists → pipeline falls back to `siglip` |

Only one Qwen model is kept resident (module cache); SigLIP stays resident until `unload()`.

## Speed (measured in T07, V100, fp16, SDPA)
See `reports/T07_tagger_vlx.md` (seconds per clip for base/lora at batch 12, and `results/T07_hook/`).

## Training / evaluation
- Labels: `scripts/tagger/label_qwen.py` → `scripts/tagger/build_agreement.py` → `data/v1/tagger/labels.jsonl`.
- Training: `bash scripts/train_tagger.sh` (no args; GPU `$CUDA_VISIBLE_DEVICES`, default 6; auto-resume;
  90-min wall guard; output `runs/tagger/`, adapter in `runs/tagger/final` at the end).
- Evaluation: `bash scripts/eval_tagger.sh` → `results/T07_tagger_eval/metrics.json`.
- `src/omnimix/checkpoints.py::find_tagger` already resolves `runs/tagger/{final,best,checkpoint-*}`.

## Caveats
- The LoRA is trained on agreement pseudo-labels (fields where Qwen3-VL zero-shot and SigLIP 2 zero-shot agree);
  it can at best reproduce the agreed subset and is evaluated against the same kind of labels plus a 20-clip
  gold set hand-labelled by an AI session (small; indicative only).
- V1 footage is T1 (research-only); the adapter is a derivative of research-only data.
