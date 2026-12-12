# Coupler → L2 adapter interface (T05 → T08)

The L2 gated adapters (`core.GatedCrossAttnAdapter`, 15 on Wan2.2-Fun-5B-InP, SPEC §6) are conditioned on the
**coupler's video tokens** plus beat-local music tokens. T05 provides both a precomputed export and the code to
compute the tokens on the fly (SPEC §6: in L2 the coupler stays trainable).

## 1. Precomputed export (frozen T05 coupler)

`python scripts/export_coupler_tokens.py [--coupler runs/coupler/best.pt] [--windows data/v1/windows.csv]
[--out data/coupler_tokens/v1_windows.npz]` — ~20 s on one V100. One row per V1 bridge window (row order =
`data/v1/windows.csv`):

| key | shape / dtype | meaning |
|---|---|---|
| `window_id`, `video_id`, `split` | (N,) str | join keys with `data/v1/windows.csv` / `metadata_*.json` (clip file stem = `window_id`) |
| `valid` | (N,) bool | False if the edit's soundtrack has no analysis (tokens are zeros) |
| `center_s`, `center_beat` | (N,) float32 / int64 | window centre in the source video (s) and nearest soundtrack beat |
| **`video_tokens`** | (N, 8, 512) fp16 | `TransitionCoupler` output `video_tokens` (`Kv = 8` queries, `d_model = 512`) — **the adapter condition** |
| `audio_tokens` | (N, 8, 512) fp16 | `audio_tokens` (for the ACE-Step adapters, or concatenated with the video tokens) |
| `z_video`, `z_audio` | (N, 256) fp16 | unimodal contrastive embeddings (L2-normalised) |
| `impact` | (N, 64) fp16 | sigmoid of `impact_logits`, 64 points over the 32-beat audio window |
| `fx_curves` | (N, 4, 64) fp16 | `zoom_motion, flash, blur, shake` in [0, 1] |
| `vtrans_logits` | (N, 8) fp16 | `VIDEO_TRANSITIONS` logits |

A sidecar `v1_windows.json` records the checkpoint, counts and `all_finite`. How each event is built (identical to
the R7 real pairs the coupler was trained on; `t05.cut_event_item`): audio = the edit soundtrack's beats
`center_beat + [-16, 16)` (side 0 before / 1 after the centre) through `MusicTokenizer`; video = SigLIP 2 tokens of
`shot_a` (outgoing) and `shot_b` (incoming) from the R5 bank through `ShotTokenizer`; the 4 boundary-frame slots
masked (`frames_valid = False`, as in training); `kind = video_cut`. Missing shot ids give invalid shot slots (the
MHA null key keeps the output finite).

The audio context is the per-beat equivalent of `core.gather_windows(music_tokens, centers=center_beat[:, None],
half_width=16, valid=beat_valid)` → `(windows (B, 1, 32, d), rel_beat (B, 1, 32), ok (B, 1, 32))` on the soundtrack's
`MusicTokenizer` tokens. It is identical when the tokens are computed with window-relative `time_sec`, which is what
`AnalysisStore.music` does.

## 2. Feeding the adapters

```python
import numpy as np, torch
from omnimix.core import build_bridge_adapters, attach_adapters, HOST_BACKBONES
tok = np.load("data/coupler_tokens/v1_windows.npz")
row = {w: i for i, w in enumerate(tok["window_id"])}
idx, adapters = build_bridge_adapters(**HOST_BACKBONES["wan2.2-fun-5b-inp"], d_cond=512, every=2, d_inner=512)
# per training batch of window ids `wids`:
i = [row[w] for w in wids]
cond = torch.from_numpy(tok["video_tokens"][i]).cuda()              # (B, 8, 512), fp16
cond_valid = torch.from_numpy(tok["valid"][i]).cuda()[:, None].expand(-1, 8)   # (B, 8) bool
handles = attach_adapters([dit.blocks[j] for j in idx], adapters,
                          lambda: {"cond": cond, "cond_valid": cond_valid})
```
- `d_cond = 512` (= `OmniMixConfig.d_model`). The coupler tokens have no time axis: use them **without**
  `q_time` / `k_time` (global condition), or give all 8 tokens `k_time` = the window centre if they are concatenated
  with time-stamped music tokens in one adapter.
- **Beat-local music tokens** (separate condition, T04): `data/r7/music_local.parquet` + `datasets.music_local(pointer,
  t0_s)` give (50, 1024) MERT frames at 25 Hz over [−1, +1) s around an event; project 1024 → 512 (or build those
  adapters with `d_cond = 1024`) and use `GatedCrossAttnAdapter(window=0.3)` with `q_time` = latent-frame times and
  `k_time` = MERT frame times, both in seconds (one latent frame = 4 frames / 24 fps ≈ 0.167 s).
- One adapter can take both conditions only if it uses no time window: the window applies to all keys, so the 8
  time-less coupler tokens would be cut off by `window = 0.3`. Use two adapter sets (global coupler tokens; beat-local
  music frames with `window = 0.3`), or one set with `window = None`.

## 3. On the fly (coupler trainable in L2)

```python
from omnimix import t05
import omnimix.data.datasets as ds
t05.use_snapshot()                        # same bank / indices the coupler was trained on
coupler = t05.load_coupler("runs/coupler/best.pt", "cuda").train()   # CouplerModel = CouplerFrontEnd + TransitionCoupler
store, bank = ds.AnalysisStore(), ds.ShotBank(ds.DATA / "r5")
items = [t05.cut_event_item(store, bank, vid, center_beat, shot_a, shot_b, wid) for ...]
b = t05.to_device(ds.collate_coupler(items), "cuda")
with torch.autocast("cuda", dtype=torch.float16):
    out = coupler(b)                       # out["video_tokens"]: (B, 1, 8, 512)
cond = out["video_tokens"][:, 0]
```
Keep the coupler's own losses (`core.coupler_loss` on R7 batches, `t05.hard_negative_nce`) as auxiliary terms if it
is fine-tuned, so its tokens keep their meaning. Checkpoint format: `{"model": CouplerModel.state_dict(),
"cfg": asdict(OmniMixConfig), "step", "val", "snapshot"}`; `t05.load_coupler` rebuilds it.

## 4. Caveats

- The coupler was trained on R7 synthetic events (programmatic transitions) and R7 real cuts **without**
  boundary frames (frames exist only for 12 val edits). Its real-cut sync accuracy is at chance (see
  `reports/T05_planner_coupler.md`), so the video tokens mostly carry shot content plus the music context, not a
  verified beat offset. If L2 gains nothing from them, the ablation "adapters fed zeros" (ARCHITECTURE §evaluation)
  applies.
- Tokens come from fp16 autocast; the export checks they are finite (`all_finite`).
