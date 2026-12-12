# EDL schema `omnimix.edl/1` (T05 → T09 renderer)

Produced by `omnimix.plan.plan()` / `python -m omnimix.plan`; checked by `omnimix.plan.validate_edl()` (tests:
`tests/test_t05_plan.py`). One JSON object per aftermovie. All times are seconds on the **output timeline** unless
the field name contains `src`; beats are indices on the output beat grid (`beats.time_s`).

## 0. Calling it

```python
from omnimix.plan import TrackSpec, plan, load_shot_table, validate_edl
shots, meta = load_shot_table("shots.parquet", "shots_siglip.npy")
tracks = [TrackSpec("data/analysis/a1/<id>.npz", audio="a.flac", b0=0, b1=256),
          TrackSpec("data/analysis/a1/<id2>.npz", audio="b.flac", b0=32, b1=300)]
edl = plan(tracks, shots, meta, planner="learned")   # or planner="rules" (fallback / ablation, no model)
assert validate_edl(edl) == []
```
CLI: `python -m omnimix.plan --tracks a.npz:0:256 b.npz:32:300 --audio a.flac b.flac --shots shots.parquet
--shot-feats shots_siglip.npy --planner {learned,rules} --out edl.json` (or `--r5-episodes <eid> ...` for held-out
R5 episodes). `--planner-ckpt` / `--coupler-ckpt` default to `runs/planner/best.pt` / `runs/coupler/best.pt`.
The rules arm needs no checkpoint and no GPU.

## 1. Inputs

**Tracks** (`TrackSpec`): `analysis` = an analysis npz in the T04 layout (`data/analysis/<set>/<item>.npz`, keys
`beats, ibi, beat_in_bar, bar_in_phrase, section, energy, mert, key_idx, bpm, drop_beats`; produce new ones with
`scripts/analyze_music.py`), `audio` = file for the renderer, `[b0, b1)` = beat range used, in mix order.

**Shot table** (`load_shot_table(parquet, feat_npy)`), one row per candidate shot; `feat_npy` is (N, 1152) SigLIP 2
so400m features of the shot (middle frame or mean of frames), row-aligned:

| column | type | meaning |
|---|---|---|
| `shot_id` | str | stable id, copied to the EDL |
| `path` | str | source clip file |
| `src_in_s`, `src_out_s` | float | usable range inside the clip (s) |
| `shot_type` | int | index into `core.SHOT_TYPES` (default 7 = other) |
| `source_type` | int | index into `core.SOURCE_TYPES` (default 3 = other) |
| `q_blur, q_shake, q_exposure, q_noise, q_aesthetic, q_vqa` | float | quality features (R5 bank conventions; higher blur/shake/noise = worse) |
| `motion_mag`, `motion_dir` | float | motion features |
| `artist_visible` | float | 0..1 |
| `anchored` | bool | clip is synced to a master-track position (performance moment) |
| `track_id`, `t_start`, `t_end` | int, float, float | for anchored clips: `datasets.track_int(item)` of the track and the synced span (s in the track) |

Missing optional columns default to 0 / not anchored.

## 2. Top level

| key | type | meaning |
|---|---|---|
| `schema` | str | `"omnimix.edl/1"` |
| `planner` | str | `"learned"` or `"rules"` |
| `created` | str | ISO time |
| `fps` | int | 24 (video bridges are generated at 24 fps) |
| `duration_s` | float | output length |
| `n_beats` | int | beats on the output grid |
| `beats` | obj | `time_s` (n_beats, strictly increasing, from 0), `downbeat` (bool), `track` (index of the track whose beat it is), `src_beat` (beat index inside that track) |
| `tracks` | list | per track: `index, name, analysis, audio, bpm, key_idx, b0, b1, out_start_beat, out_end_beat` |
| `shots` | list | the edit, in order (section 3) |
| `cuts` | list | `len(shots) - 1` cuts (section 4) |
| `audio_transitions` | list | one per track junction (section 5) |
| `models` | obj | checkpoint paths or `"rules"` |
| `plan_time_s` | float | planning wall time |
| `diversity` | obj | shot-diversity stats (T14): `enabled`, `planner_raw` (clip usage of the raw planner segments), `final` (`cap`, `n_usable_clips`, `distinct_clips`, `max_per_clip`, `relaxations`, `per_clip`) |

Output timeline construction: track k plays its beats `[b0, b1)`; track k+1's first `n_beats` (of its transition)
play **under** track k's last `n_beats` (deck B is time-stretched by `tempo_ratio_b` to deck A), so inside a
transition the grid follows deck A and track k+1 continues from `b0 + n_beats`.

## 3. `shots[i]`

| key | meaning |
|---|---|
| `index`, `shot` (row in the shot table), `shot_id`, `path` | which clip |
| `start_beat`, `end_beat` | `[start, end)` on the output grid; contiguous, first starts at 0, last ends at `n_beats` |
| `t_in_s`, `t_out_s` | output times (= `beats.time_s[start_beat]`, end of beat `end_beat - 1`) |
| `src_in_s`, `src_out_s` | range to read from the clip; free clips are centred in their usable range; anchored clips follow the music position |
| `speed` | playback rate (1.0; < 1 = slow motion when the clip is shorter than the slot, min 0.5) |
| `hold_last_frame` | true if even at 0.5× the clip is shorter than half the slot: hold its last frame |
| `transition_out` | `null` for the last shot, else `{"type": VIDEO_TRANSITIONS name, "duration_s", ...}` (below) |

`transition_out` parameters (centred on the cut, `beat_s` = median beat length):
- `hard_cut`, `match_cut`: `duration_s` 0;
- `dissolve`: 1 beat; `flash`: 1/4 beat; `whip_pan`, `zoom_blur`, `glitch`: 1/2 beat;
- `generated_bridge`: `bridge_frames` (4k+1, 17–49, Wan2.2 VAE constraint), `bridge_fps` 24, `duration_s` =
  frames / 24 — the video-bridge model is conditioned on the last frame of this shot and the first frame of the next;
- if the cut is the impact of an audio transition, `fx` = `{"controls": FX_CONTROLS, "points": 64, "values": (4, 64)}`
  in [0, 1] spanning the whole audio transition (`zoom_motion, flash, blur, shake`).

## 4. `cuts[i]`

`{"beat", "time_s", "on_downbeat", "transition"}` — `beat` = `shots[i+1].start_beat`; every cut lies on the beat
grid (validator tolerance ±70 ms; by construction 0), `transition` = `shots[i].transition_out.type`.

## 5. `audio_transitions[k]` (junction track k → k+1)

| key | meaning |
|---|---|
| `from_track`, `to_track` | track indices |
| `technique` | `core.MIX_TECHNIQUES` name; `generated_bridge` = render the overlap with the ACE-Step audio bridge (repaint `audio_bridge.start_s..end_s`) |
| `length_bars`, `n_beats` | transition length (4 beats per bar) |
| `start_beat`, `end_beat`, `start_s`, `end_s` | the overlap on the output grid |
| `deck_a`, `deck_b` | `{"track", "src_start_s", "src_end_s"}`: what each deck plays during the overlap (source seconds) |
| `tempo_ratio_b` | bpm_A / bpm_B: time-stretch factor for deck B |
| `impact_beat`, `impact_s` | where the hit lands; snapped to a downbeat within ±2 beats; **always a cut** |
| `video_transition` | `VIDEO_TRANSITIONS` name used at the impact cut |
| `audio_bridge` | `{"generate": bool, "start_s", "end_s"}` |
| `automation` | `{"stems": STEMS, "controls": MIX_CONTROLS, "points": 64, "deck_a": (4, 6, 64), "deck_b": (4, 6, 64)}`; values in [0, 1], `points` evenly spaced over `[start_s, end_s]` |
| `fx` | `{"controls": FX_CONTROLS, "points": 64, "values": (4, 64)}` |
| `source` | `"learned"` (TransitionCoupler) or `"rules"` (R1 templates + R7 rule book) |

Automation units are those of `core.DifferentiableDJMixer` (render it with `mixer(stems_a, stems_b, automation[None])`,
stacking `deck_a`/`deck_b` to (2, 4, 6, 64)): `gain` linear 0..1; `eq_low/mid/high` 0..1 → −26..+6 dB with 0 dB at
26/32 = 0.8125; `filter` bipolar (0.5 = off, < 0.5 low-pass sweeping down, > 0.5 high-pass sweeping up); `echo_send`
0..1 into a beat-synchronous feedback delay (`beat_sec` = deck A's beat).

## 6. Decision rules shared by both arms

- Tempo difference > 6 % or Camelot distance > 2 between the decks → `technique = generated_bridge` (hard rule in
  both arms: R1 contains no clashing pairs, so the coupler never learned this case).
- The learned arm takes the transition length from the coupler run on audio only (before the edit exists) and
  technique / automation / FX / impact / video transition from a second coupler run that also sees the outgoing and
  incoming shots (their SigLIP features stand in for boundary frames).
- Each impact is forced to be a cut (nearest cut within ±2 beats moved there, else the shot is split and the best
  other available shot takes over).
- Shot diversity (T14, `plan(..., diversity="on")`, default on; `omnimix.diversity`): the planner decides the cut
  points and scores shots; the shot of every segment is then re-picked greedily in time order under a per-clip cap
  `ceil(2 * n_segments / n_usable_clips)`, no clip of the previous 2 segments, no overlapping source seconds of a
  clip (windows packed into unused parts of a shot), a coverage bonus for unused clips and a per-use penalty
  (z-scored planner scores); anchored shots keep their synced span. Constraints are relaxed in tiers only when the
  pool allows nothing else (counted in `diversity.final.relaxations`). A repair pass re-checks the segments after
  the impact cuts. `diversity="off"` keeps the raw planner choice.
- Pipeline bridge policy (`pipeline/edit.promote_bridges`): planner bridges joining two shots of the same clip become
  hard cuts (`transition_out.demoted_same_clip`); promoted bridges (`transition_out.promoted`) are cross-clip cuts
  only (unless none exist), phrase starts first, then the lowest SigLIP cosine.

## 7. Validation (`validate_edl`)

Required keys; schema version; strictly increasing beat grid of length `n_beats`; shots contiguous and covering the
grid, non-empty, `src_out_s ≥ src_in_s`; every non-last shot has a valid `transition_out`, the last has `null`;
`len(cuts) == len(shots) - 1`; every cut within 70 ms of a grid beat; techniques valid; automation shape (4, 6, 64)
per deck, finite, in [0, 1]; impact inside its transition and on a cut.
