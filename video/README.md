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
