# Design research

Notes on every reference studied before designing OmniRecord's identity and UI. For each one: what it is, what we borrow, what we avoid, and why. Studied on 2026-12-12.

The synthesis is in section 11. Decisions taken with the team are in section 12.

---

## 1. hackstage.ai: the event itself

**What it is.** The hackathon site. 24 hours, Bucharest, 12–13 December, "(RE)THINK HOW WE WORK. ENTERTAINMENT 2.0". Five challenges, plus a **jackpot challenge: "Automated content for artists", meaning UGC-style videos for artists and their songs, made automatically for TikTok and Instagram.** OmniRecord answers the jackpot head-on: fan UGC in, a feed-ready video out, with a prediction of how it will land. The presentation site should say so plainly.

> **Update, 12 December:** the team locked in the **Content & Production** challenge, so the presentation site names that one instead of the jackpot.

**Identity as observed.**
- Pure black canvas, white type. One loud accent: a yellow announcement bar. Late in the page the canvas flips to warm off-white for the prizes.
- Display type is a heavy geometric grotesque in all caps, very tight, at huge sizes ("HACKSTAGE", "€15,000"). Body text is a neutral sans.
- Eyebrows and labels are small monospace caps with numbered sections ("01 · THE IDEA", "04 · SCHEDULE").
- The signature motif is a **morphing particle point cloud**. A sphere of partner logos becomes an equalizer, then a building, a film clapper and a euro sign as you scroll.
- Headings reveal on scroll: grey text fills to white as it enters.
- A marquee ticker of industries (MUSIC / FESTIVALS / FILM / TOURING / CREATORS / BRANDS / FANS / LIVE).

**Borrow.** Only the content insight: the presentation site should name the challenge we entered (Content & Production, see the update above).

**Avoid (decided: "fully our own").** Any echo of the event's look:
- the black/white/yellow scheme
- the heavy all-caps grotesque as a signature
- numbered mono eyebrows in their "01 · THE IDEA" style
- **the morphing particle point cloud**

Our swarm visual comes from our own vocabulary instead: persona sigils and the P × N agent grid. Generic patterns that many products share (mono micro-labels, big numerals) are still allowed, but never in a combination that reads as Hackstage.

## 2. The jury and their companies

The jury is music business and tech: Global Records (label, CEO and marketing), Beach, Please! (festival), Bible Chat (product), Vidra Productions (film), WBT (talent management), Genezio (AI), an artist (The Motans), a producer, and a Google COO. These are the people who post "send us your clips". Our buyer persona is sitting at the jury table.

| Company | Look | Takeaway |
|---|---|---|
| **Global Records** | Black site whose whole home page is a mosaic of muted music-video stills. The logo is the only chrome. | **Footage is the hero.** Let real video carry the color. Keep UI chrome quiet around players. |
| **Beach, Please!** | Black, neon green, condensed all-caps headlines over a moody artist photo, countdown chip. | Festival energy comes from **condensed caps and one neon accent on black**. |
| **Genezio** | Dark, mint accent, editorial sans, mono eyebrows, product cards with AI "fan-out" lists. | An AI product explaining its reasoning in a calm card ("citations, query fan-outs, perceptions") is close to our explainability need. |
| **Bible Chat** | Bright green consumer app, rounded, friendly. | Mass-market polish; reminds us the upload page is a consumer surface. |

**Pattern across all of them:** dark first, one saturated accent, heavy or condensed caps, mono micro-labels, cinematic footage.

**Our space:** nobody on the jury owns purple. A violet/aubergine identity with a sunset gradient stands apart from yellow (Hackstage), green (Beach, Please!, Genezio, Bible Chat) and Global Records' monochrome.

## 3. Reel: "10 design tips for better UI/UX" (Instagram, @li.on.ai)

Watched frame by frame: downloaded locally, 33 s, 1080×1920. Frames were extracted at 1 fps for overview and the demo panel was cropped at 4 fps to see each transition. The audio was transcribed locally with Whisper. Every tip is a side-by-side **Before / After** demo on a light card. Nine are real tips; the tenth is a comment bait.

| # | Tip | What the frames show | Where it lives in OmniRecord |
|---|---|---|---|
| 1 | **Pulse to confirm** | "Save" turns into "✓ Saved". In the After, the check draws in, then a soft ring pulses out from the button once. | Clip ✓ on the upload page; "Winner picked"; persona weight saved; QR downloaded. |
| 2 | **Expand the same element** (shared `layoutId`) | A small card grows into the detail view. Your eye never loses it. The Before cross-fades two unrelated boxes. | Candidate card → full candidate view; clip thumbnail → player; persona chip → persona card; the top-3 podium → results detail. |
| 3 | **Cross-fade icons with scale + blur** | Copy icon → check icon passes through a blurred, slightly scaled frame. A hard swap reads as a glitch; a blur reads as a morph. | Copy link → copied; play ↔ pause; upload icon → spinner → ✓/✗. |
| 4 | **Rubber band past the edge** | A list dragged past its end stretches, then springs back. A hard stop feels broken. | Clips grid, persona carousel and top-3 swipe on mobile; the upload file list. |
| 5 | **Reveal with masks** | The image wipes in from a clip edge and the caption rises from behind a mask line. Fades are fine, but a wipe is an entrance. | Hero headlines; score reveal; candidate posters entering; section reveals on the presentation site. |
| 6 | **Stage the focus** | When a dialog opens, the busy, colorful background dims, desaturates and blurs. | Picking the winner (everything but the chosen candidate steps back); playing a candidate; the consent sheet on upload. |
| 7 | **Frequency of use** | A command list that animates every highlight vs. one that moves instantly. The more something is used, the less it should animate. | Admin navigation, tables, filters and keyboard moves stay instant. Motion is spent on rare, meaningful moments (swarm, reveal, pick). |
| 8 | **Fitts's law** | A tiny, far "×" vs. a big, close "Got it" button. | **The upload page**, one-handed in a dark room: full-width bottom buttons in the thumb zone, no tiny targets. |
| 9 | **Hick's law** | An eight-item menu vs. three choices. Every extra choice slows people down. | Upload has one decision per screen. Results: three candidates, not ten. Each candidate has one primary action ("Pick this one"). |
| 10 | **Doherty threshold** | A like that waits on a spinner vs. one that responds instantly (optimistic UI). Respond in under 400 ms. | Exclude a clip, toggle a persona, change a weight: optimistic update, roll back on error with a toast. Upload shows progress immediately, before the presign returns. |

**Borrow:** all of it, as named motion principles in `DESIGN.md`. Each principle maps to a concrete component and a token (duration, easing, spring).

**Avoid:**
- The reel's own visual style (light grey card, orange placeholders): it's a teaching device, not an identity.
- Over-applying motion. Tip 7 is the governor for the rest.

## 4. Mobbin (mobbin.com)

**What it is.** A library of 600k+ shipped screens and flows from real apps and sites, with an MCP server so agents can query it. Most content is behind sign-in.

**Borrow.**
- Use it as a research tool once signed in. The flows worth pulling are camera-roll pickers and multi-file uploads, consent sheets, video players and trimmers, compare views, onboarding with QR codes, and "AI is working" states.
- Their landing page has a small agentic pattern worth stealing. A prompt runs and shows staged status lines ("Curating apps… Gathering insights… Found 5 apps") before results land. This is the honest, step-by-step agent narration we want for the swarm.
- App icons set inline in the headline. We could set clip thumbnails or persona glyphs inline in our hero sentence.

**Avoid.** Treating patterns as templates. We take flow structure from Mobbin, not visuals.

## 5. Skiper UI (skiper-ui.com)

**What it is.** About 106 "uncommon" shadcn/ui components, inspired by Rauno Freiberg's *Devouring Details* and Emil Kowalski. Built with Motion. Most are paid (Premium); some are free.

**Seen and relevant.**
- **Animated number** (free, skiper37): digits roll through a masked column with a fade at the edges. This is the **FEO score reveal**, and the clip-duration readout on upload.
- **Dynamic island** (premium): a pill that morphs from "● 0:02 Recording" to "Recording saved" with a thumbnail. This is the pattern for **upload progress on the fan page**: one pill that morphs through uploading → checking → ✓.
- **Progressive blur** and **SVG clip-path mask** (free): edges of scroll areas, masked reveals (reel tip 5).
- **Canvas crowd** (free): an illustrated, anonymous crowd that animates. A possible hero for the presentation site, as long as it stays generic.
- Per-letter staggered display headline on their own hero ("UN-COMMON COMPONENTS" with each letter rolling in).
- **Video player 001** (free) and **card swipe carousel** (free): candidate playback, mobile top-3.

**Borrow.** The free components as starting points (source copied into `packages/ui`, restyled). The premium ones as ideas only, rebuilt by us.

**Avoid.** Copying premium source (license). Stacking several "crazy hover" effects on one page.

## 6. Componentry (componentry.dev)

**What it is.** A dark, open-source collection with editable source and a CLI. WebGL heroes, text animation and visual effects.

**Seen and relevant.**
- Hero backgrounds:
  - **Spectral Ribbon**: magenta → violet → yellow light on pure black, slow liquid motion.
  - **Dither Prism Hero**: purple-pink prismatic dithering.
  - **Silk Aurora** and **WebGL Liquid**.
  - Spectral Ribbon is the closest existing thing to a "GTA VI sunset on black" atmosphere.
- **Dithered logo** and **Particle typography**: logos and type made of particles that disperse and reassemble around the cursor.
- **Kinetic text reveal** (blur + stagger by word, character or line), **Text morph**, **Letter cascade**.
- **Music player** (a vinyl with a tonearm): a fun nod for the track upload step, if we ever want one.

**Borrow.**
- One WebGL atmosphere for the presentation hero (sunset ribbon or dither, in our palette).
- Kinetic text reveal for headlines.
- The particle logo and typography effects are out: too close to Hackstage's point cloud (see section 1).

**Avoid.**
- WebGL anywhere in `apps/upload` (bundle, battery, bad phones).
- WebGL in admin outside the results reveal.
- Always provide a static poster for reduced motion and low-power devices.

## 7. Refero Styles (styles.refero.design)

**What it is.** A library of 2,000+ AI-readable `DESIGN.md` design systems extracted from real sites. Each comes with Tailwind v4, CSS-variable and design-token exports.

**What its DESIGN.md looks like** (the Raycast entry, "midnight command center, coral neon"):
- A theme line and a one-paragraph prose summary of how the brand "reads".
- Tokens tables: Colors (Name | Value | Token | Role), Typography (each face with its role, sizes and why), Spacing and Shapes.
- Components, Do's and Don'ts, Surfaces, Elevation, Imagery, Layout.
- **Agent Prompt Guide**, Similar Brands, Quick Start.

**Borrow.**
- This structure for our `docs/DESIGN.md`, especially **the prose "how it reads" summary, Do's and Don'ts, and an Agent Prompt Guide**. Coding agents will implement most of the UI, so the guide pays for itself.
- A Tailwind v4 `@theme` export alongside the tables.

**Avoid.** Picking someone else's system wholesale. Raycast-style "single neon accent on near-black" is a useful baseline, and we differ through the gradient, the burgundy, and the footage.

## 8. 21st.dev

**What it is.** The largest community registry of shadcn-compatible React components: animated heroes, shaders, backgrounds, AI chats, themes. Each comes with copy-paste code and a ready prompt for coding agents.

**Seen and relevant.**
- Category depth for things we need: animated heroes, shaders, video, AI chat and agent UI, galleries.
- "Re-skin your whole app in one paste" themes. This confirms that a token-only theme layer over shadcn/ui is the normal approach now.
- A hover preview where a highlighted word gets a colored underline as the text animates in. A nice inline-emphasis pattern for the presentation copy.

**Borrow.** Specific components as starting points, once each license is checked (they vary by author).

**Avoid.**
- Community components of uneven quality.
- Mixing several authors' motion styles. Everything we adopt is re-tokenized to our durations and easings.

## 9. Watermelon UI (ui.watermelon.sh)

**What it is.** 600+ free, open-source components, blocks and dashboards, free for commercial use. Dark "technical" aesthetic with a lime accent.

**Seen and relevant.**
- Telemetry styling:
  - mono caps labels in brackets ("[ AI AGENT ]", "// FEATURE BENTO", "SYS.READY")
  - crosshair corner marks on cards
  - a faint dot grid background
- **Segmented pixel meters**: a bar of segments filling left to right, and a small grid of squares lighting up ("SYS.READY"). **This is the swarm progress visual: a P × N grid, one cell per persona-agent run, each lighting up as its verdict lands.**
- Rolling digit counters, a morphing "Notify me" button, a knob slider.
- Dashboard blocks, useful scaffolding for admin pages.

**Borrow.**
- The pixel-grid meter for swarm progress.
- Bracketed mono labels for agent and system states (sparingly).
- The corner-mark card detail for the "live" panels only.

**Avoid.**
- The full sci-fi telemetry look across the whole app. It would fight the warm sunset and the footage, and turn the product into a terminal.

## 10. The GTA VI palette (mood reference)

**What it is.** The user asked for a theme "similar to GTA VI purple, with soft burgundy touches if it fits and is accessible". Rockstar publishes no official values, so we sampled the live GTA VI page (rockstargames.com/VI) on 2026-12-12.

| Sample | Hex | Where |
|---|---|---|
| Page ink | `#141323` → `#0E101F` | Page background, a navy-violet near-black |
| Aubergine frame | `#1C002F` / `#260236` | The deep purple frame around the key art and the logo outline |
| Gradient top | `#3C5FCB` | Blue at the top of the "VI" |
| Gradient middle | `#943498` | Orchid-violet, the "GTA VI purple" |
| Gradient lower | `#DA677A` | Coral pink |
| Gradient bottom | `#FA9452` | Sunset orange |
| Banner | `#FDC19A` | Peach of the palm-tree banner |
| Supporting | `#716697`, `#353172` | Dusty violet, indigo |

The mood: **a sunset gradient (blue → violet → magenta → coral → orange) sitting on a deep aubergine-ink night.** It is Miami/Vice: warm, cinematic, nightlife.

**Contrast check (WCAG 2.2).** Ratios against our likely dark canvas (`#0E0B1A`) and light canvas (`#FBF8FF`):

| Color | on dark | on light | White text on it | Verdict |
|---|---|---|---|---|
| Orchid `#943498` | 2.96 | 6.23 | 6.55 | **Fill and light-mode text only.** Fails as text or borders on dark (needs 4.5 and 3.0). |
| Violet `#8B3DFF` | 3.89 | 4.74 | 4.99 | OK for large text and UI parts on dark; borderline for body text. |
| Lilac `#B58CFF` | 7.55 | 2.45 | — | **The violet for text, links and focus rings on dark.** |
| Magenta `#D63BA8` | 4.67 | 3.95 | 4.16 | Accent text on dark passes AA. |
| Coral `#DA677A` | 5.74 | 3.22 | — | Good on dark. |
| Orange `#FA9452` | 8.71 | 2.12 | — | Good on dark only. |
| Burgundy `#7A2440` | 1.99 | 9.27 | 9.75 | **Fill with white text, or text on light. Never text or lines on dark.** |
| Soft burgundy `#9E3B5A` | 2.98 | 6.19 | 6.51 | Same rule. |
| Rose `#E48AA6` | 7.85 | 2.35 | — | Burgundy's tint for text on dark. |

**What follows from that.**
1. Purple and burgundy are **surface and fill colors** (buttons, chips, cards, tinted panels) carrying white text. On dark, text and focus rings use their **light tints** (lilac, rose). Each brand hue needs a ramp of about 11 steps from the start, as in Tailwind or Radix.
2. Burgundy fits as the **warm counterweight** to violet: it's the color of a velvet curtain or a wine-dark stage. It suits surfaces (an aubergine-to-burgundy panel gradient, the "polarizing" state, the winner's frame) more than accents.
3. The full sunset gradient is too loud for everyday UI. Reserve it for the few moments that matter: the logo, the FEO score, the winner reveal, the presentation hero. Everyday UI uses a single violet.
4. The data-viz palette (personas, criteria) can be drawn from the same sunset family (blue, violet, magenta, coral, orange, peach), extended with a teal for separation. It must be validated for color-vision deficiency (the `dataviz` skill has a validator), and series must never be told apart by color alone.

**Borrow.** The mood and the gradient's order of hues.

**Avoid.** Anything that imitates the game or Rockstar:
- no "VI" lockup or Pricedown-style lettering
- no stylized-illustration collage, palm-tree banners or "Vice"/"Leonida" vocabulary
- no characters

A real company's look must not be copied. The palette direction is ours to use; the brand assets are not.

## 11. Synthesis

### What OmniRecord should feel like
**A night at the show, read by a precise instrument.** Warm, cinematic and alive where fans and footage are; exact and calm where organizers make decisions. The concert supplies the color (footage, the sunset gradient, crowd energy). The product supplies the precision (numbers, curves, evidence).

### Principles we take into the directions
1. **Footage is the hero** (Global Records). UI chrome recedes around video. Players get the biggest, darkest stage on the page.
2. **The swarm is visible, honest and explainable** (Mobbin's staged agent lines, Watermelon's pixel grid, Genezio's reasoning card). Every number opens to show where it came from. Agents spawn as cells marked with their persona's sigil, verdicts stream in as cards, and scores resolve with rolling digits. Everything is driven by real job states, never fake progress.
3. **Motion means something** (the reel). Shared-element expansion, blur cross-fades, masked reveals, rubber banding, focus staging, optimistic responses. Frequent actions are instant and rare moments are choreographed.
4. **One-hand, dark-room ergonomics for fans** (Fitts, Hick, Doherty). One decision per screen, thumb-zone buttons, a morphing progress pill, tiny bundle, no WebGL.
5. **Violet everyday, sunset for the big moments, burgundy for warmth.** Accessible tints on dark. Gradient budget: a handful of moments per surface.
6. **Type: a display face of our own for the big numbers and claims, a neutral sans for UI, mono for system and agent labels.** We pick these on their own merits, deliberately unlike the event's heavy all-caps grotesque.
7. **DESIGN.md in the Refero shape** with an Agent Prompt Guide, plus a Tailwind v4 `@theme` export.

### Component sources, by license
- **Free to copy and restyle:** Skiper's free components, Watermelon UI (free for commercial use), Componentry (open source; check each item's license).
- **Ideas only, rebuilt by us:** Skiper premium, 21st.dev items until their license is checked.
- **Everything adopted** is re-tokenized to our colors, durations and easings, and gets a reduced-motion fallback.

### Open questions for the team
Asked in the session; answers recorded below.

## 12. Decisions

Taken with the user on 2026-12-12.

| Question | Decision | Consequence for the directions |
|---|---|---|
| How does the GTA VI purple lead? | **Sunset gradient.** Aubergine/ink base, violet as the everyday primary, burgundy for warm surfaces. The full blue → violet → magenta → coral → orange gradient only on big moments. | Gradient budget per surface: logo, FEO score, winner reveal, presentation hero. Everything else is single-violet. |
| Echo Hackstage's look? | **Fully our own.** No echoes. | No particle point cloud, no heavy all-caps grotesque signature, no "01 · X" numbered mono eyebrows. Our own type pairing and swarm visual. |
| Which surfaces get a light theme? | **Dark-first, light too.** Dark by default everywhere. Admin and the presentation site also get a light theme. Upload is dark-only. | Every token in light and dark for web and admin. Upload ships a single low-glare dark theme. |
| How do personas look? | **Abstract sigils.** A hand-built geometric glyph per persona in its own data-viz color. In the live swarm, agents are cells or marks in that color. | We need a sigil system (a generative grammar, so any persona from ingestion gets one) and a data-viz palette of 8 or more distinguishable hues. Color is never the only identifier: sigil shape and name always accompany it. |

| What is the logo? | **The sliced disc** (approved after two ChatGPT rounds and a market check, see `design/brand/PROMPTS.md`). A solid disc cut once by an off-centre diagonal gap: the O of Omni, the recording light, and the edit. | Every direction uses this mark. The directions differ in wordmark, type, color balance, surfaces and motion. |

| Which identity direction? | **C. Encore** (chosen 2026-12-12; see `docs/design/DIRECTIONS.md` and the Claude Design canvas). It must be accessible, and the light and dark themes must match smoothly. | Light (lilac paper, burgundy actions) is Encore's canonical look. Dark ("wine") is a full equal theme. Admin and web follow the OS setting, with a toggle. The fan upload page stays dark-only. This replaces the earlier "dark by default everywhere". |

Still open (sensible defaults until told otherwise):
- **Demo display.** The demo will likely be projected, so the results screen is designed for projector legibility: high contrast, large numerals, nothing critical under 14 px.
- **Mobbin.** If the user is signed in to Mobbin in Chrome, pull specific flows (camera-roll multi-upload, consent sheets, video compare, AI-working states) before the directions are finalized.
