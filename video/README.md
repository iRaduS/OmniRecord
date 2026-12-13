# OmniRecord pitch video

A 2-minute, 16:9 narrated pitch for the hackstage.ai Content & Production challenge, built with [Remotion](https://www.remotion.dev). It is its own npm project, not a yarn workspace, so the monorepo's lint and format checks skip it.

## What's in it

| Path | What |
|---|---|
| `script.json` | The narration, one line per scene. Change a line, then regenerate its voice. |
| `src/scenes/*.tsx` | The 13 scenes. Visuals sync to the moment a word is spoken (`at('scene', 'phrase')` in `src/timeline.ts`). |
| `src/kit.tsx` | Shared pieces: laptop and phone frames, screen pans, the brand-cut entrance, kinetic type, sound cues. |
| `public/screens/` | Real captures of the dashboard and the fan page on demo data (the fictional Selene Arcade show). |
| `public/footage/` | Concert stills generated in ChatGPT: people from behind, no faces, logos or text. |
| `public/audio/` | ElevenLabs narration (with word timings in `manifest.json`), music and sound effects. |

## Commands

```bash
npm install
npm run studio                                   # preview and scrub in the browser
npm run render                                   # out/omnirecord-pitch.mp4
node scripts/stills.mjs feo pick --at=0.5        # quick stills of some scenes into out/stills
```

Audio needs `ELEVENLABS` (or `ELEVENLABS_API_KEY`) in the repo's `.env`:

```bash
node scripts/eleven.mjs voices                   # list voices
node scripts/eleven.mjs vo <voiceId> [sceneId…]  # narration with word timings
node scripts/eleven.mjs music 140                # music bed, seconds
node scripts/eleven.mjs sfx                      # sound effects
```

`vo` normalizes each line to −16 LUFS with ffmpeg, so the voice sits above the music.

Screens are re-captured from the running apps on demo data: `node scripts/capture-admin.mjs`, `node scripts/capture-admin-extra.mjs` (admin on :5174) and `node scripts/capture-fan.mjs <clips…>` (upload app with `VITE_USE_FIXTURES=true` on :5176).

## Assets not in git

`public/screens/` (about 50 MB) and `public/footage/` (about 25 MB) are gitignored, so a fresh clone typechecks but can't render until they are back:

- **Screens:** re-capture them with the scripts above.
- **Footage:** the ChatGPT stills aren't reproducible. Unzip the shared `OmniRecord-footage.zip` into `public/footage/`.

Narration, music and sound effects stay in git (about 5 MB): regenerating them costs ElevenLabs credits and changes the word timings.

## Platform demo (screen recording)

A plain screen recording of the running platform on a real event, from sign-in to the picked video: no titles, narration or music, only the sound of the clips that play on screen. The Killa Fonic cut is `out/demo/killa-fonic-demo.mp4` (gitignored).

```bash
node scripts/record-demo.mjs --event <eventId> [--from <section>] [--take <name>] [--dry] <clip>...
node scripts/cut-demo.mjs                        # demo-edl.json → out/demo/killa-fonic-demo.mp4
```

- `record-demo.mjs` drives the dashboard (1920×1080) and the fan upload page (a phone) with Playwright and records each as an mp4 from Chrome's screencast, with a drawn pointer, plus `marks.json` with the moment of every beat. It needs the whole stack running (`yarn dev` and the analyzer) and reads `SEED_DEMO_EMAIL` and `SEED_DEMO_PASSWORD` from `.env` (`ENV_FILE` points elsewhere, as from a worktree).
- A fan really uploads the clips through the event's link. The pick is staged and never sent: the selection request is blocked and the page leaves for the video inside the undo window.
- `--dry` stops before Send and the pick. `--from clips` signs in off camera and records from that section on, with no upload.
- `demo-edl.json` lists the segments by take and mark, with a speed for each. The sound of the clip preview and of the picked video comes from copies in `out/demo/media/`.
