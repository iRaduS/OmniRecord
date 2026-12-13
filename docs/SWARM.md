# The Swarm: persona agents and FEO scoring

The swarm answers one question per event: **of the N candidates OmniMix-1 produced, which will this artist's audience receive best in the feed?** It outputs an FEO score out of 100 per candidate, a ranking and the top-K (default 3), each with evidence an organizer can read.

Prior art: `../swarm` (a Python prototype in the hackstage folder) tested this idea on fan-clip mashups. We keep its best lessons (verdict field order, retention curve, per-persona standardization, keeping the editor's verdict away from personas) and rebuild it as RabbitMQ-driven workers that write verdicts and scores to Postgres.

## 1. Pipeline per render job

```mermaid
flowchart TB
  C["N candidates<br/>(+ EDL each)"] --> A["A. Analyze<br/>analyzer, no LLM<br/>1 job / candidate"]
  A --> P["B. Perceive<br/>vision LLM<br/>1 job / candidate"]
  P --> E["C. Editor pass<br/>1 job / candidate"]
  P --> S["D. Persona agents<br/>P x N x R jobs"]
  E --> G["E. Aggregate<br/>pure code<br/>1 job / render"]
  S --> G
  G --> K["FEO scores, ranking, top-K"]
```

| Stage | Runs | What it does | Why it is separate |
|---|---|---|---|
| **A. Analyze** | once per candidate | Measures the video with no model: shots and cuts, quality per shot, audio energy, beats, drops | Deterministic, cheap, and good at what LLMs are bad at (exact timing, sharpness, beat sync) |
| **B. Perceive** | once per candidate | A vision model describes every shot from 1–4 keyframes | All personas then "see" the same video, and we pay for vision N times instead of P × N |
| **C. Editor** | once per candidate | One model reads the whole timeline and scores craft | An objective anchor. Personas never see it, so they are not anchored by it. |
| **D. Personas** | P × N × R | Each persona reacts in character to one candidate | Independent runs, safe to parallelize and retry one by one |
| **E. Aggregate** | once per render | Turns verdicts into scores, retention curves and a ranking | Pure function, unit-tested, explainable |

P = enabled personas (default 5), N = candidates (from OmniMix, typically 5–10), R = repeats per persona (default 1; 2–3 reduces noise).

**How a run starts and moves** (`services/api/src/swarm`): when OmniMix-1 completes a render, the API starts the Swarm by itself; admins can also start it from the Renders screen ("Run the Swarm", or "Score again" on a scored render, which replaces the scores). Each candidate restarts from what is stored: no dossier → `candidate.analyze`, no timeline → `swarm.perceive`, else straight to scoring. Workers report `job.running|done|failed.<type>`, and after each settled job the API's pure `decideSwarm` picks the next step under a row lock on the render: wait, spawn the editor and persona runs once every candidate is described, aggregate once every run has settled at quorum, or stop. A run below quorum waits for the failed verdicts to be retried; the event moves to `review` once every candidate is scored.

## 2. Stage A: analysis (`services/analyzer`, job `candidate.analyze`)

Input: the candidate MP4 and its EDL. When OmniMix supplies the EDL, its shots and clip ids are used directly; otherwise cuts are detected.

Output: `analysis/dossier.json` plus `analysis/frames/*.jpg` (512 px wide).

```json
{
  "durationS": 181.2, "width": 1080, "height": 1920, "fps": 30,
  "shots": [
    {
      "n": 1, "start": 0.0, "end": 2.1, "clipId": "c_19…", "kind": "fan|generated",
      "quality": { "sharpness": 0.71, "exposure": 0.55, "blownHighlights": 0.08, "shake": 0.22, "vertical": true,
                   "labels": ["sharp", "steady"] },
      "frames": ["frames/1.jpg", "frames/2.jpg"]
    }
  ],
  "audio": {
    "lufs": -9.8, "clippingRatio": 0.001,
    "energyHalfSec": [0.31, 0.35, "…"],
    "tempoBpm": 124.0, "beatsS": [0.48, 0.97, "…"],
    "rises": [{ "t": 47.5, "strength": 0.83 }],
    "cutsOnBeat": 0.78
  },
  "contributors": { "distinctClips": 41, "distinctSubmissions": 33 }
}
```

The schema is `CandidateDossierSchema` in `packages/contracts/src/swarm.ts` (the analyzer validates against its JSON Schema). Decided with M4:
- `shots` are numbered 1, 2, 3… in playback order with no gaps, and `end > start`. `clipId` is the EDL's clip id, or `null` for generated shots and for cuts detected without an EDL. `frames` (at most 4) are relative to the analysis prefix.
- `quality.labels` lists only what stands out, from a fixed vocabulary: `sharp`, `soft`, `steady`, `shaky`, `dark`, `well-lit`, `blown-out`. An unremarkable shot has none.
- `audio.energyHalfSec` is scaled so the loudest half-second of this video is 1. `tempoBpm` is `null` when no tempo is found.
- `audio.cutsOnBeat` is the share of cuts within 0.1 s of a beat in `beatsS`.
- `test/fixtures/candidate-analysis.json` in the swarm-worker is a complete example (dossier plus perception).

Lessons from the prototype that carry over:
- Detect cuts with per-frame light normalization, so strobes and pyro don't count as cuts.
- Measure sharpness relative to the rest of the video, not against an absolute threshold.
- Mark generated bridge shots (`kind: "generated"`) from the EDL. That matters for disclosure and for the editor's judgment.

## 3. Stage B: perception (`swarm.perceive`)

One vision-capable LLM role (`roles.vision`). Shots are batched (default 3 shots per call, 1–4 frames per shot, seen together so the model can judge motion). Per shot:

```json
{ "n": 7, "whatHappens": "Artist raises the mic to the crowd during the chorus",
  "view": "mid-crowd, slightly left", "performerVisible": true, "crowdVisible": true,
  "moment": "singalong", "obstruction": "phone screens in the lower third",
  "onScreenText": "none", "visualEnergy": 8 }
```

The perception is then rendered into a deterministic **timeline text**. This is what personas actually "watch":

```
VIDEO A (3:01, 74 shots from 41 fan clips; 2 generated transitions)
Format: Vertical video, fan-filmed concert clips edited together over the song.
Music energy per 10s: ▂▃▅▇█▇▅▆██▇▅▃▂▃▅▇█   tempo ~124 BPM
Big energy rises at: 0:47, 1:52, 2:30   Cuts on the beat: 78%
Sound: -9.8 LUFS, clipping on 0.1% of samples

[0:00-0:02] SHOT 1 (2.1s; sharp, steady; music ▃)
   Wide shot of the stage lights coming on, crowd silhouettes
   view: back of the floor; shows: performer, crowd; moment: intro; visual energy 6/10

[0:02-0:04] SHOT 2 (1.9s; shaky, dark; cut on the beat; music ▄)
   Phones held up in the dark crowd, the stage far away
   view: middle of the crowd; shows: crowd; moment: verse; visual energy 4/10; obstruction: phone screens in the lower third; on-screen text: "[handle]"
…
```

Rendering rules (`src/perception/timeline.ts`, pinned by `test/timeline.test.ts`):
- Every candidate is "VIDEO A" to its agents, so a letter or an order can't bias them.
- A shot's music block is the mean of the half-second energy windows inside it, on 8 levels (▁ to █). A cut within 0.1 s of a beat is "on the beat". Rises weaker than 0.5 are not listed, and at most the 6 strongest are.
- Generated shots say `generated transition`. Clip ids, contributor names and OmniMix metadata never appear.
- Every free-text field from perception (and from persona cards) is scrubbed before it reaches a prompt: emails, links, @handles and phone numbers become `[email]`, `[link]`, `[handle]`, `[number]`. A caption can read a fan's watermark off the screen.

Backends that accept images also get the **hook frames** (the first 3 seconds) and one contact sheet. Text-only backends get the timeline alone.

> Why not hand every agent the raw video? Few backends accept video (CLI bridges, Ollama and most APIs do not), and it would cost P times the vision work for no gain in consistency.

## 4. Stage C: editor pass (`swarm.editor`)

One call per candidate (`roles.editor`) with the full timeline and the dossier numbers. It returns craft scores (0–100) and two sentences of notes:

| Craft criterion | Looks at |
|---|---|
| `hook` | Does the first 3 s establish the moment and the artist? |
| `pacing` | Shot length against song energy; no dragging, no seizure-cutting |
| `variety` | Angles, distances, contributors; no repeated clip runs |
| `musicSync` | Cuts on the beat, cuts aligned to drops and rises |
| `picture` | Sharpness, exposure, shake, obstructions |
| `sound` | Loudness, clipping, dropouts (from the dossier) |
| `arc` | Build, peak, release across the 3 minutes |
| `artistVisibility` | Enough clear shots of the performer at the key moments |

`craftScore` is their mean, computed by us, not by the model, and it enters the FEO score with weight `feoWeights.craft`. **Personas never see the editor's output.** The reply is `EditorReviewSchema` (`{ notes, craft }`, notes first for the same reason as the verdict's field order). The editor also gets a measurements block: shot count and lengths, distinct clips and submissions, generated transitions, cuts on the beat, loudness, clipping and picture issues by label.

## 5. Stage D: persona agents (`swarm.evaluate`)

### Spawning

"Spawning the swarm" means enqueueing P × N × R `swarm.evaluate` jobs once every candidate is perceived. Each job is one independent agent run: a stateless, schema-constrained LLM call with the persona as system prompt. Concurrency is the RabbitMQ prefetch for that backend. Failed runs retry individually. A slow or broken persona never blocks the others.

### What one agent receives

- **System:** the persona card rendered as instructions, a short fan-base context (artist, top content formats, what this persona follows the artist for), and role-play and calibration rules:
  - "React exactly as this person would, scrolling on your phone. Not as a critic, and not politely."
  - "Most videos are average for you (40–60). 90+ is something you would send to friends right now."
  - "If you would scroll away, say at which second and why. Refer to shots by number."
- **User:** the anonymized timeline ("Video A"), plus hook frames when the backend supports images, and the duration bounds.
- **Never:** the editor review, other personas' verdicts, other candidates, OmniMix metadata, contributor names.

### Verdict schema (`VerdictSchema` in `packages/contracts/src/swarm.ts`)

The field order is deliberate: the agent notices and reacts first and scores last, which makes smaller models noticeably more coherent.

```json
{
  "firstImpression": "string. What you notice in the first 3 seconds, 1 sentence",
  "moments": [{ "t": 47.5, "feeling": "chills when the crowd takes the chorus" }],
  "watchedUntilS": 74,
  "scrollReason": "string, or 'none' if you watched it all",
  "favoriteShot": 7,
  "leastFavoriteShot": 3,
  "criteria": {
    "hook": 0, "energy": 0, "emotion": 0, "artist": 0,
    "crowd": 0, "sound": 0, "visual": 0, "shareable": 0
  },
  "wouldShare": 0,
  "wouldComment": 0,
  "comment": "string, max 25 words, in your own voice",
  "why": "string, 2 sentences",
  "overall": 0
}
```

All scores are integers 0–100. Validation:
1. Parse with zod. On failure, make one repair call (the text parts of the request, the rejected answer and the zod error). If that fails too, the persona run fails as non-retryable with `invalid persona_verdict after one repair: <reason>`. A backend's permanent refusal (4xx, refusal) also fails the run; timeouts, 429, 5xx and network errors retry the job.
2. Clamp ranges: `watchedUntilS` and moment times above the duration, and shot numbers above the shot count, are clamped to the bound and the clamp is recorded. The rest of the verdict is still usable, so it is not rejected. The JSON Schema sent with each call already carries this video's bounds, so backends with native structured output enforce them.
3. Flag an anomaly when `overall` differs from `taste` (the criteria mean weighted by `criteriaWeights`) by more than 25 points, strictly. Anomalies are kept and shown, not dropped.

### FEO criteria (persona side)

| Key | The persona answers | Default weight |
|---|---|---|
| `hook` | Do the first 3 seconds stop my scroll? | 0.20 |
| `energy` | Does it keep the energy and pacing up? | 0.15 |
| `emotion` | Are there moments that give me chills or make me feel something? | 0.15 |
| `artist` | Do I see the artist enough, the way I want to? | 0.10 |
| `crowd` | Does it feel like being there, with a real crowd vibe? | 0.10 |
| `sound` | Does the music land and sound good? | 0.10 |
| `visual` | Is it watchable: sharp, steady, not blocked? | 0.10 |
| `shareable` | Would I send it or tag friends? | 0.10 |

The weights are configurable per event (`criteriaWeights`) and must sum to 1.

## 6. Stage E: aggregation (`swarm.aggregate`, pure code)

Notation: candidate *c*, persona *p* with audience weight *w_p* (from ingestion, normalized to sum to 1; equal weights if missing), repeat *r*, duration *D_c*.

**Persona score.** Combines what they say with what they do, averaged over repeats:

```
taste(c,p)   = Σ_k criteriaWeights[k] · criteria_k(c,p)                 // 0–100
watch(c,p)   = 100 · watchedUntilS(c,p) / D_c                           // 0–100
ps(c,p)      = 0.5 · taste + 0.3 · watch + 0.2 · wouldShare             // 0–100
```

**Absolute appeal.** Comparable across events:

```
A(c) = Σ_p w_p · ps(c,p)
```

**Relative index.** Separates candidates that LLMs rate similarly, because raw scores bunch up. For each persona, standardize across this render's candidates:

```
z(c,p) = (ps(c,p) − mean_c ps(·,p)) / (std_c ps(·,p) or 1)
R(c)   = clamp(50 + 20 · Σ_p w_p · z(c,p), 0, 100)        // with N = 1, R(c) = A(c)
```

**Craft.** `C(c) = craftScore` from the editor.

**FEO score:**

```
FEO(c) = round(feoWeights.absolute · A + feoWeights.relative · R + feoWeights.craft · C)
default feoWeights = { absolute: 0.5, relative: 0.3, craft: 0.2 }
```

**Ranking:** by FEO descending. Ties go to the higher hook retention, then the lower disagreement.

**Per-candidate outputs** (`candidate_scores`):

| Field | Definition |
|---|---|
| `feo`, `absolute`, `relative`, `craft` | as above |
| `criteria` | weighted mean per criterion across personas (for the radar chart) |
| `retention[t]` | Σ_p w_p · 1[watchedUntilS(c,p) ≥ t] for t = 0…D_c in 1 s steps |
| `hookRetention` | retention at t = 3 s |
| `halfLifeS` | first t where retention < 0.5 (null if never) |
| `disagreement` | weighted std of ps(c,·). Over 20 marks the candidate **polarizing**. |
| `shareIntent` | Σ_p w_p · wouldShare |
| `topComments` | one simulated comment per persona, ordered by persona weight |
| `byPersona` | ps, watch, criteria, comment and why, for each persona |

Top-K (default 3) are marked `rank ≤ topK`, and the event moves to `review`.

### Decisions made while implementing (M4)

The formulas above left these open; `test/aggregate.test.ts` checks each one with hand-worked numbers.

| Question | Decision |
|---|---|
| Repeats | A persona's taste, watch, share and criteria are averaged over its valid repeats first. ps is linear, so this equals the mean of per-repeat scores. |
| A persona has no valid verdict for a candidate | Persona weights are renormalized over the personas that did answer, for A, criteria, share intent, disagreement and retention. The failure stays visible in `byPersona` with its error. |
| `std` in z | Population std over the candidates that persona scored, with a floor of 1 point: `z = (ps − mean) / max(std, 1)`. Without the floor, a persona that rates 70 and 70.5 would weigh that half-point like a full standard deviation. |
| Σ w·z with missing personas | Same renormalized weights as for A. With fewer than two scored candidates, R = A. |
| Editor pass failed | C is null and FEO renormalizes: `round((wa·A + wr·R) / (wa + wr))`. |
| Rounding | FEO rounds the unrounded parts (`Math.round`). A, R, C, criteria, share intent, disagreement and the per-persona parts are reported to 1 decimal, retention to 4. |
| Retention range | t = 0 … floor(D). A full watch stays at 1 on the last sample. With repeats, a persona contributes the share of its repeats still watching. |
| Hook retention and half-life | retention[3] (the last sample if the video is shorter). Half-life is the first t with retention < 0.5. |
| Disagreement | Weighted population std of ps(c,·); polarizing means strictly over 20. |
| Ties | FEO as displayed (the integer), then hook retention (4 decimals) higher, then disagreement (1 decimal) lower, then OmniMix's candidate index, then id. Compared at displayed precision so float noise can't decide. |
| Candidates without any verdict | feo, absolute, relative and the other scores are null; they rank after every scored candidate and never enter the top K. |
| `topComments` | The first valid repeat's comment per persona, by persona weight (then key). |

The output shape is `CandidateScoreSchema` in `packages/contracts/src/swarm.ts`: the same fields and types the admin Results screen renders, plus `candidateId`, `polarizing` and `topComments`. The API adds the candidate's letter, status, duration, poster, editor note and credits.

## 7. Per-event configuration (`events.swarm_config`)

```json
{
  "personaCount": 5,
  "topK": 3,
  "repeats": 1,
  "criteriaWeights": { "hook": 0.2, "energy": 0.15, "emotion": 0.15, "artist": 0.1,
                       "crowd": 0.1, "sound": 0.1, "visual": 0.1, "shareable": 0.1 },
  "feoWeights": { "absolute": 0.5, "relative": 0.3, "craft": 0.2 },
  "quorum": 0.8,
  "allowFallbackPersonas": true,
  "roles": { "vision": "bridge", "editor": "bridge", "persona": "bridge" },
  "maxLlmCalls": 400,
  "language": "en"
}
```

`roles` name backends defined in env (see [contracts/llm-providers.md](contracts/llm-providers.md)), optionally as `backendId:model`. `maxLlmCalls` is a hard budget: the orchestrator refuses to spawn beyond it and says so in the UI.

## 8. Cost and time per render

Calls = N (perceive batches, about shots/3 each) + N (editor) + P·N·R (personas).
Example: N = 10, ~70 shots, P = 5, R = 1 → about 240 perception calls + 10 editor calls + 50 persona calls.

The prototype measured 8 personas × 2 videos in ~20 s on a hosted model, and ~9 minutes on local qwen3:8b. Local models also scored much more generously, which the relative index absorbs, but quality still needs checking per backend.

## 9. Quality and calibration

- **Sanity set** (`services/swarm-worker/src/fixtures/candidates.ts`): three edits of the same show (a strong human edit, a naive beat-cut, a deliberately bad cut), generated from a fixed seed. The swarm must rank them strong > naive > bad on every configured backend. `yarn workspace @omnirecord/swarm-worker swarm:dry-run` runs it on the fake backend (`test/pipeline.test.ts` checks it); add `--use-env` to run it on the backends in `.env`. Run it before a demo and after any prompt change.
- **Stability:** score the same render twice; the Spearman correlation of the rankings should be ≥ 0.7. If it is lower, raise `repeats`.
- **Persona differentiation:** personas must disagree in the expected directions (the audio purist punishes bad sound; the casual scroller punishes a slow intro). A swarm that agrees on everything is one persona with five names.
- **Closing the loop (after the POC):** publish winners, pull real reach, watch time and shares from the platform APIs, and fit `criteriaWeights`, `feoWeights` and the persona weights against real outcomes. That feedback loop is what turns FEO from a heuristic into a model.

## 10. Code layout (`services/swarm-worker`)

```
src/
  llm/            provider interface, registry (roles → backend + model), openai-compatible and fake
                  adapters, concurrency limiter, retry with backoff, structured output with one repair
  perception/     timeline renderer (shot batching and the vision prompt: next)
  editor/         editor prompt, measurements, craftScore
  personas/       persona prompt, verdict checks, evaluate
  aggregate/      pure scoring functions and aggregateRender
  swarm/          the in-memory pipeline for one render (dry run, sanity set)
  fixtures/       fixture personas and the sanity-set candidates
  jobs/           RabbitMQ consumers (stubbed until the database wiring), job error mapping
  dry-run.ts      yarn swarm:dry-run
test/
  aggregate.test.ts   formulas against hand-computed fixtures
  timeline.test.ts    timeline format against a hand-written analysis fixture
  pipeline.test.ts    sanity set on the fake backend
  live.test.ts        optional, against a real openai-compatible endpoint (needs LLM_BACKENDS)
```
