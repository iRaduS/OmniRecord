# Prompt for the build session

Paste everything below the line into a new Claude Code session in this repository.

---

You are the frontend build lead for **OmniRecord**, a hackathon product (hackstage.ai, December 2026).

**What OmniRecord does:**
- Labels and concert organizers create an event and get a QR upload link.
- Fans upload clips of at most 15 seconds.
- OmniMix-1, a colleague's video model, edits the clips into candidate 3-minute mashups.
- A swarm of AI persona agents, one per fan-base segment, watches every candidate and scores it with an FEO score (Feed Engine Optimization, out of 100).
- The organizer compares the top 3, picks one, and credits the fans whose clips are in it.

Your job: implement the approved design system, **Encore**, and build the three frontends to production polish:
- `apps/web`: the presentation site.
- `apps/admin`: the dashboard for labels and organizers.
- `apps/upload`: the public fan page behind the QR code.

The user loves this identity. Every detail in `docs/DESIGN.md` matters. Match it exactly, keep it accessible, and make the light and dark themes match smoothly.

## 1. Get the design work into your checkout

The monorepo skeleton (M0) is on `main`. The design work lives on the local branch `refs/heads/claude/design-identity-5add44`, which is not merged into `main` and not pushed.

1. Check whether your checkout has `docs/DESIGN.md`.
2. If it doesn't, tell the user and ask whether to merge `refs/heads/claude/design-identity-5add44` into your branch. Merge only after they say yes.

The design branch adds:
- `docs/DESIGN.md`
- `docs/design/RESEARCH.md`, `docs/design/DIRECTIONS.md` and this prompt
- `design/brand/` (logo, favicons, PROMPTS.md)
- `design/tokens/` (`encore.tokens.json`, `encore-theme.css` and their generators)
- `design/reference/encore_geometry.py`

## 2. Read before you write code

1. `CLAUDE.md`, `README.md` and `docs/ARCHITECTURE.md`: the ground rules.
   - The API is the only way into the data.
   - Files move only through presigned URLs.
   - Validate with the zod schemas from `packages/contracts`.
   - No fan PII to third parties: self-host fonts, use no CDNs.
   - Commits use the imperative mood, with no Co-Authored-By trailers.
2. **`docs/DESIGN.md`, all of it.** It is the source of truth and wins over everything else, including the canvas.
3. `docs/PRODUCT.md` §4 (flows), `docs/API.md` (endpoints per screen), `docs/SWARM.md` §5–6 (verdict schema and what the results screen shows), `docs/DATA_MODEL.md` (statuses).
4. `docs/design/DIRECTIONS.md` and `docs/design/RESEARCH.md` §3, for the UX reel's interaction rules.
5. **The Claude Design canvas:** https://claude.ai/artifact/Fw9VxiBKVTx8UKRCUByUsr. It belongs to the user, so open it in their browser.
   - Encore's boards: `#artboard-C-identity`, `#artboard-C-theme`, `#artboard-C-hero`, `#play-C-results` (press Pick: stage the focus), `#artboard-C-upload`.
   - The foundations board: `#artboard-Main`.
   - Read each one before building its surface and compare your result against it.
6. `design/reference/encore_geometry.py`: the exact geometry of the mark, the persona sigils, the radar and the retention curve. Port it to TypeScript.

Load these skills and follow them:
- `frontend-design:frontend-design` and `design-taste-frontend` for craft and the finish gate. **Purple and violet are explicitly requested by the user for this brand, so the taste skill's "never violet" rule does not apply here.**
- `dataviz` for every chart.
- `run` or the built-in browser to view your work.

## 3. Build order (commit after each milestone on your own branch)

### M1. `packages/ui`, the design system
- Create the workspace `@omnirecord/ui`, exporting source TS/TSX (no build step). Add it to the root workspaces if needed.
- Copy `design/tokens/encore-theme.css` to `packages/ui/src/styles/theme.css` and export it as `@omnirecord/ui/theme.css`.
- Each app's `src/index.css` becomes:

```css
@import 'tailwindcss';
@import '@omnirecord/ui/theme.css';
@source '../../../packages/ui/src';
```

- **Fonts:** add `@fontsource-variable/anybody` and `@fontsource-variable/onest`, self-hosted with latin and latin-ext subsets. Follow the loading rules in DESIGN §4; on upload, Anybody uses `font-display: optional`.
- **shadcn/ui:** initialise in CSS-variables mode with components under `packages/ui/src/components`. Restyle them to DESIGN §8 and remove shadcn's default palette and radius values.
- **Brand components:** `Mark`, `Wordmark` and `PersonaSigil`, using the angle and offset hash from the persona key (DESIGN §7).
- **Charts:** plain SVG and React, no chart library: `FEOScore`, `ScoreBreakdownBar`, `CriteriaRadar`, `RetentionCurve`, `SwarmGrid`. Each has an `aria-label` summary and a "View as table" toggle.
- **Motion** (`motion/react` with `LazyMotion` + `domAnimation`): shared springs, `layoutId` patterns, a stage-the-focus helper and number roll, all behind `useReducedMotion` (DESIGN §6).
- **Theme:** the `ThemeToggle` (Light, Dark, System), plus the boot script in the `index.html` of admin and web (DESIGN §14). Upload hard-codes `data-theme="dark"`.
- **A dev-only kit page** at `/kit` in admin: every component in every state, in both themes, side by side. This is how you and the user review the system.

### M2. `apps/web`, the presentation site (DESIGN §11)
- The hero follows the C-hero board.
- Then the problem, how it works (a true sequence: Scan, Upload, Mix, Swarm, Pick), FEO explained, who it's for, and the close with "Open dashboard".
- Say plainly that OmniRecord answers hackstage's jackpot challenge ("automated content for artists").
- One orchestrated hero entrance; one section per screen at 1440 × 900. No WebGL.

### M3. `apps/admin`, the dashboard (DESIGN §11, §10)
- **Shell:** top bar, org switcher, theme toggle, event tabs.
- **Screens:**
  - events list and event overview, with the Generate checklist
  - upload link with QRCard (SVG and 2048 px PNG download via `qrcode`)
  - clips grid with exclude (optimistic)
  - personas, with weight and enable (optimistic) and fan-base facts
  - renders: the render timeline, the Swarm grid and the verdict stream, polled with TanStack Query
  - **results:** winner card, runners-up, verdict cards, editor's notes, pick with stage-the-focus and Undo, then the credits band
  - the jobs table
- **The agentic patterns in DESIGN §10 are required:**
  - every animation maps to a real API state
  - every number has a "Why?" popover with the formula and values
  - failed and missing verdicts are shown with Retry
  - quorum and budget messages appear when they apply
- **Data:**
  - Use the real API endpoints from `docs/API.md` through typed TanStack Query hooks with the `packages/contracts` schemas.
  - Where an endpoint is not live yet, use fixtures behind `VITE_USE_FIXTURES=true`.
  - The fixtures reproduce the canvas demo: the fictional artist "Selene Arcade", org "Northside Live", 8 candidates, 5 personas (Rave Kid 28%, Superfan 24%, Casual Scroller 21%, Audio Purist 15%, Aesthetic Curator 12%), FEO 84 / 79 / 71, with Video C polarizing because Casual Scroller leaves at 0:06.
  - Admin never touches the database or S3 directly.

### M4. `apps/upload`, the fan page (DESIGN §11), always dark, phone first
- **Flow:** event card → who's filming (group, one primary) → consent (versioned text from the API, never pre-checked) → pick up to 10 clips → sending → checked → thank you.
- **Clip rules:**
  - Reject clips over 15.0 s on the device before uploading, by reading the duration from a hidden `<video>`.
  - Upload straight to S3 with presigned PUT, using `XMLHttpRequest` for upload progress.
  - Per-file retry with backoff, using `POST /public/submissions/:id/clips/:clipId/retry`.
  - Show an offline banner, and keep the server's ✓/✗ with its reason per clip.
- **Motion:** CSS only. No Motion, Radix or chart code in this bundle.
- **Budget:** initial JS at most 60 KB gzip. Measure it with `vite build` and gzip sizes and report the number.
- **Ergonomics:** one decision per screen; full-width 58 px primary buttons in the thumb zone; every target at least 44 px.

### M5. Brand assets still to finish
- **Favicons and app icons:** wire `design/brand/favicon/*` into every app's `index.html`. Give upload a minimal web manifest using the wine theme colour.
- **OG and social images** (1200 × 630) for web and upload: build them from the brand (paper or wine ground, sunset disc, Anybody wide) and export PNGs into `design/brand/og/`.
- **Generated images:** if you want any, such as presentation hero imagery or textures, make them with Codex.
  - Use the ChatGPT desktop app (`com.openai.codex`) through computer use; read the `anthropic-skills:computer-use` skill first.
  - Ask the user before every download.
  - Record each prompt and file in `design/brand/PROMPTS.md`.
  - No real artists, brands or logos; concerts stay generic and anonymous.

## 4. Quality bar: look at everything you make

- **Run it.** Start the Vite dev servers (`yarn dev`: web :5173, admin :5174, upload :5175) and view them in the browser pane. Check:
  - every screen at 375, 768, 1280 and 1920 px, plus 320 for overflow
  - light and dark (upload: dark only)
  - reduced motion
- **Accessibility, WCAG 2.2 AA:**
  - run axe on every screen in both themes and fix what it finds
  - keyboard-only pass: focus always visible (3 px violet ring) and never hidden under sticky bars
  - screen-reader labels per DESIGN §13
  - only semantic tokens in components, no raw hex in apps
  - new colours go through `design/tokens/build_tokens.py` so the contrast checks run
- **Compare** each surface against its canvas board and DESIGN.md before you call it done, and tell the user what you saw.
- **Polish:** every empty, loading (skeleton), error and success state from DESIGN §8; microinteractions from the reel rules in DESIGN §6; nothing fake, so no invented scores or progress.

## 5. Working rules

- Work on your own branch. Commit after each milestone with an imperative message and no Co-Authored-By trailers. Don't push or open a PR without asking.
- Keep `docs/DESIGN.md` current. A new component or token goes into it in the same commit.
- Contracts in `packages/contracts` are shared with colleagues: never change one without asking the user.
- Report at each milestone: what you built, the URLs to open, screenshots at the four widths, axe results, the upload bundle size, and anything not done or not verified.
