# T04 data formats (contract between the T04 builders, the loaders in `src/omnimix/data/` and T05/T06/T08)

Vocabularies and index orders come from `src/omnimix/core.py` (`SECTIONS`, `SHOT_TYPES`, `SOURCE_TYPES`,
`VIDEO_TRANSITIONS`, `MIX_TECHNIQUES`, `MIX_LENGTHS_BARS`, `STEMS`, `MIX_CONTROLS`, `FX_CONTROLS`, `EVENT_KINDS`, `IGNORE=-100`).
Keys use `src/omnimix/data/music_utils.py` (0..11 major C..B, 12..23 minor C..B, 24 unknown). Audio is decoded only via
`src/omnimix/data/audio_io.load_audio` (ffmpeg, deterministic). Times are seconds unless a name ends in `_beat(s)`/`_bar(s)`.

## 1. Music analysis — `data/analysis/<set>/<item_id>.npz` (+ `data/analysis/<set>/index.parquet`)
Sets: `e` (soundtracks of the edits = `data/raw/v1/*.mp4`), `a1` (`data/raw/a1/*.mp3`), `r` (`data/raw/r/*.{m4a,mp3}`).
`item_id` = file stem. One npz per item (written atomically: tmp file + rename), keys:

| key | dtype, shape | meaning |
|---|---|---|
| `version` | int | 1 |
| `src_path` | str | repo-relative source path |
| `duration_s` | float64 | decoded duration |
| `beats` | float64 (Nb,) | Beat This! (final0, minimal post-processor) beat times, s |
| `downbeats_raw` | float64 (Nd,) | Beat This! downbeat times as predicted (often irregular) |
| `downbeats` | float64 (Nd',) | regularised 4/4 grid: every 4th beat, phase = majority vote of the raw downbeats in 16-bar windows (switch after two consecutive wins) |
| `beat_in_bar` | int8 (Nb,) | 0..3, 0 on downbeats (beats before the first downbeat counted backwards mod 4) |
| `bar_idx` | int32 (Nb,) | bar number, first downbeat = bar 0 (negative before) |
| `bar_in_phrase` | int8 (Nb,) | (bar_idx - phrase_phase) mod 8 |
| `phrase_phase` | int | bar offset of the 8-bar phrase grid |
| `bpm` | float64 | 60 / median inter-beat interval |
| `ibi` | float32 (Nb,) | local inter-beat interval, s (last = previous) |
| `key_idx`, `key_conf`, `key_margin` | int, float, float | key (see music_utils), KS correlation, margin |
| `key_method` | str | `ks_cqt` (Krumhansl-Kessler on a CQT chroma) |
| `lufs` | float64 | integrated loudness (ITU-R BS.1770, pyloudnorm, stereo 44.1 kHz) |
| `energy` | float32 (Nb, 3) | MusicTokenizer `energy`: [rms_norm, onset_norm, centroid_norm], each roughly in [0, 1.5] |
| `rms_db` | float32 (Nb,) | per-beat RMS, dBFS |
| `bands_db` | float32 (Nb, 3) | per-beat band energy low (<200 Hz) / mid (200-2500 Hz) / high (>2500 Hz), dB |
| `onset` | float32 (Nb,) | per-beat mean onset strength (raw) |
| `section` | int8 (Nb,) | SECTIONS index from the energy rules (intro, build, drop, break, outro, unknown) |
| `phrase_beats`, `phrase_level`, `phrase_delta_db` | int32 (K,), int8 (K,), float32 (K,) | downbeat-aligned phrase boundaries (beat index), level 8/16/32 bars, energy change across the boundary (dB) |
| `cue_beats`, `cue_kind`, `cue_score` | int32 (C,), int8 (C,), float32 (C,) | cue candidates (beat index); kind 0 = mix-in, 1 = mix-out, 2 = both |
| `drop_beats` | int32 (D,) | drops (beat index of the drop downbeat) |
| `mert` | float16 (Nb, 1024) | MERT-v2-FullSong last hidden state, mean-pooled over the 25 Hz frames inside [beat_i, beat_i+1) |
| `mert_frames` | float16 (T25, 1024) | sets `e`, `a1` only: the 25 Hz frames (frame k covers [k/25, (k+1)/25) s) |
| `mert_layer` | int | hidden-state index used |
| `frac_4beat_bars`, `frac_4beat_bars_raw` | float | share of bars with exactly 4 beats on the regularised grid (≈1 by construction) / on the raw Beat This! downbeats |
| `downbeat_phase_agreement` | float | share of raw downbeats that fall on the chosen grid phase (the real downbeat-quality measure) |

`index.parquet` columns: `item_id, set, src_path, npz, duration_s, n_beats, bpm, key_idx, key_name, camelot, key_conf, key_margin,
key_confident, lufs, frac_4beat_bars, frac_4beat_bars_raw, downbeat_phase_agreement, beats_ok, n_drops, n_cues, has_mert, has_frames, tier, analysed_at`.

## 2. R4 cut grammar — `data/r4/`
- `cut_grammar.parquet`: one row per detected transition in an edit (T03 shot lists `data/v1/shots/<vid>.json`).
- `edit_stats.parquet`: one row per edit.
- `seq/<video_id>.npz`: planner supervision on the soundtrack beat grid (see §3 episode keys `cut`, `shot`, `vtrans`; `shot` indexes `shot_ids`).

## 3. R5 episodes — `data/r5/`
- Shot bank: `bank.parquet` (row i = `bank_feat.npy[i]`, float16 (N, 1152) SigLIP 2 so400m) with columns
  `bank_idx, shot_id, video_id, split, origin (real|degraded), degradation (none|phone|drone|stage), deg_params (json),
  shot_type (SHOT_TYPES idx), source_type (SOURCE_TYPES idx), q_blur, q_shake, q_exposure, q_noise, q_aesthetic, q_vqa,
  motion_mag, motion_dir, artist_visible, duration_s`.
- `episodes.parquet`: `eid, kind (real|synthetic), music_set (e|a1), music_item, split, b0, b1, n_beats, n_pool, path`.
- `episodes/<eid>.npz`: `pool` int32 (Ns,) bank indices; `cut` uint8 (Nb,); `shot` int32 (Nb,) pool index or IGNORE;
  `vtrans` int16 (Nb,) VIDEO_TRANSITIONS index at cut beats else IGNORE; beats are `[b0, b1)` of the music analysis npz.

## 4. R1 synthetic DJ transitions — `data/r1/` (`scripts/build_r1.py`, `src/omnimix/data/r1.py`)
- `transitions.parquet` (row i ↔ `automation.npy[i]`, float32 (N, 2, 4, 6, 64) in DifferentiableDJMixer units):
  `tid, split, tier, a_id, b_id, a_path, b_path, bpm_a, bpm_b, key_a, key_b, camelot_dist, template, technique
  (MIX_TECHNIQUES idx), length_bars, length_idx (MIX_LENGTHS_BARS idx), a_out_beat, b_in_beat, n_beats, a_t0_s, b_t0_s,
  win_s, beat_sec, rate_b, n_samples, impact_pos (0..1), impact_beat, b_drop_at_impact, params (json), seed, rendered,
  audio_path, instr_path, out_gain, instr_gain, peak, vocal_share_a, vocal_share_b`.
- Pairs: same split, |rate_b − 1| ≤ 0.06 (local beat-grid ratio), Camelot distance ≤ 2; windows start on cue/phrase beats.
- Re-render: `r1.render_transition(row, automation, StemSeparator(), DifferentiableDJMixer()) * out_gain` reproduces
  `audio/<tid>.flac` (mono 44.1 kHz 24-bit); check in `results/T04_r1_rerender/metrics.json`.

## 5. R3 audio bridges for ACE-Step — `data/r3/` (`scripts/build_r3.py`, `src/omnimix/data/dsp.py`)
- `train.json`, `val.json`: `{"samples": [...]}` in the ACE-Step-1.5 training_v2 dataset-JSON format (`audio_path` absolute,
  `caption`, `lyrics="[Instrumental]"`, `bpm`, `keyscale`, `timesignature="4"`, `duration`, `genre`, `is_instrumental=true`,
  `custom_tag="omx_bridge"`) plus OmniMix fields `repaint_start_s`, `repaint_end_s` (the region to generate), `kind`
  (`ramp` | `r1_middle`), `tempo_factor`, `key_shift`, `bpm_y`, `keyscale_y`, `source_track`, `tier`.
- Audio: `audio/<wid>.flac` stereo 44.1 kHz 16-bit (ACE resamples to 48 kHz), peak ≤ 0.99. `windows.parquet` has every field.

## 6. R7 coupling pairs — `data/r7/` (`scripts/build_r7.py`, `src/omnimix/data/r7.py`)
- `synth.parquet` + `synth_fx.npy` (N, 4, 64) + `synth_frames.npy` (N, 4, 1152) f16: one event per R1 transition
  (`r1_row` → R1 automation), audio = A beats around `a_center_beat` and B beats around `b_center_beat` (±8 each),
  video = R5 bank rows `shot_out`, `shot_in` + 4 SigLIP frames of the rendered programmatic transition; targets
  `technique, length_idx, vtrans, impact_idx`, `rule` = rule | deviation.
- `real.parquet` + `real_frames.npy` (M, 4, 1152): E-edit cuts; `label` 1 = true offset, 0 = `neg_kind` shift (±1–4 beats,
  `offset_beats`) or swap (audio from another edit, `audio_item`); `center_beat` indexes `data/analysis/e/<audio_item>.npz`.
- `music_local.parquet` (`eid, side0, t0_s, side1, t1_s`; side = "<set>:<item>"): beat-local music windows for the L2
  adapters — one row per positive event; `datasets.music_local(side, t0_s)` returns the (50, 1024) f16 25 Hz MERT frames over
  [−1, +1) s around the event from the analysis npz (no duplicate copy on disk); the adapters apply ±0.3 s via
  `GatedCrossAttnAdapter(window=0.3)` with times in s. Synthetic side1 points at deck B's source time (pre-stretch).

## 7. Loaders — `src/omnimix/data/datasets.py`
`PlannerDataset("r5"|"r4"|"r1")` + `collate_planner` → `planner(music, shots)` + `planner_loss(out, targets, beat_valid)`;
`CouplerDataset("synth"|"real")` + `collate_coupler` + `CouplerFrontEnd` → `coupler(ev)` + `coupler_loss(out, targets − label, valid)`;
`R3Dataset` + `collate_r3`. Checked by `tests/test_data.py` and `scripts/t04_gpu_check.py`.
