# Generation prompts

Every generated asset in `design/brand/` and the exact prompt it came from. Generated images are **concepts**: final logos and icons are rebuilt by hand as clean SVG.

Tool: the ChatGPT desktop app (Codex, `com.openai.codex`), model shown in the app as GPT-6.2, driven through computer use from the design session.

Rules for every prompt:
- No real artists' likenesses, real brands or logos.
- Nothing that imitates a real company.
- Concert imagery stays generic and anonymous.

---

## L1. Logo exploration sheet (10 concepts)

- **Date:** 2026-12-12
- **Goal:** 10 clearly different logo concepts. Pick the most modern, clean and simple one with the most impact, and avoid clichés.
- **Prompt:**

> Create one image: a clean presentation sheet of 10 distinct logo concepts for a tech product called OmniRecord, laid out as a 5-by-2 grid of equal square cells on a deep ink background (#0E0B1A), each cell numbered 1 to 10 in small grey text in its top-left corner. In every cell show one symbol, large and centered, with the wordmark "OmniRecord" set small underneath in a modern geometric sans. What OmniRecord does: at concerts, fans scan a QR code and upload short phone clips; AI edits hundreds of clips into one 3-minute video; then a swarm of AI agents, each playing a different fan segment, scores the edits so the artist's team can pick the best one. Explore one idea per concept, all clearly different: many pieces converging into one; many viewpoints focused into a single frame; a recording dot reinvented; a bold geometric letter O; layered frames stacking into a mark; a monogram built from O and R; a crowd becoming one signal; a mark built from a simple grid of cells; clever negative space; a continuous single-stroke form. Style: flat vector, geometric, minimal, solid shapes, strong silhouette, works in one color and at 16 pixels as a favicon, the restraint of a modern premium software brand. Marks in white or electric violet (#8B3DFF); at most three of the ten may use a smooth sunset gradient (blue #3C5FCB to violet #943498 to coral #DA677A to orange #FA9452). Avoid clichés and noise: no play-button triangles, film strips, clapperboards, camera or phone icons, music notes, headphones, vinyl records, sound waveforms, microphones, sparkles, brains, robots, lightning bolts, swooshes, globes, particle clouds, 3D, glows, bevels, shadows, textures, mockups or extra decorative text.

- **Output:** one 5 × 2 sheet. File: `logo/concepts/L1-exploration-sheet.png` (if downloaded).
- **Review:**

| # | Concept | Verdict |
|---|---|---|
| 1 | Pixels converging into one square | Busy; the pixel-dissolve is a data cliché. |
| 2 | Frame with rays | Sunburst cliché. |
| 3 | Violet octagon ("rec dot") | Reads as a stop sign. |
| 4 | Octagonal O | Bold but generic; a stop-sign or hex-nut feel. |
| 5 | Stacked frames | Generic windows icon. |
| 6 | O+R monogram | Reads "CR". |
| 7 | People → funnel → square | Literal clip-art. |
| 8 | 3 × 3 checker grid | Clean, and it echoes the QR code and the swarm grid, but generic. Runner-up. |
| 9 | **Four squares, each missing a quarter circle at its inner corner; a four-pointed star in the negative space** | **Chosen.** Strongest silhouette, survives at 16 px, works in one color. Meaning: four viewpoints (fans filming from every side, "omni") frame the one moment everyone caught. |
| 10 | Gradient O with a tail | Reads "Q". |

## L2. Refinement of concept 9

- **Date:** 2026-12-12
- **Goal:** a clean, large render of the chosen mark in white, gradient, light and lockup versions, as the reference for the hand-built SVG.
- **Prompt:**

> Concept 9 is the one. Refine only concept 9 and create one new image: a clean 2-by-2 brand presentation sheet of that exact mark, perfectly symmetric flat vector geometry with crisp edges. The mark: four equal squares arranged in a 2-by-2 block with narrow, equal gutters, each square missing a quarter circle at its inner corner, so the negative space in the middle forms a four-pointed concave star; it should read as one solid unit, not four separate tiles. Cell 1: the mark large and centered in pure white on deep ink (#0E0B1A). Cell 2: the same mark filled with one smooth diagonal sunset gradient running from blue (#3C5FCB) at the top-left through violet (#943498) and coral (#DA677A) to orange (#FA9452) at the bottom-right, on deep ink. Cell 3: the mark in deep ink (#0E0B1A) on soft off-white (#FBF8FF). Cell 4: a horizontal lockup on deep ink, the white mark on the left and the wordmark OmniRecord on the right in a clean, modern grotesk with tight but comfortable spacing, the mark's height matching the wordmark's cap height plus a little. No other elements, no numbers, no labels, no shadows, no glow, no texture, no mockups.

- **Output:** a 2 × 2 sheet: white on ink, sunset gradient on ink, ink on off-white, and a horizontal lockup. ChatGPT drew each tile as a pure quarter-disc centred on its outer corner, which is cleaner than the L1 cut. Not downloaded.
- **Market check: FAILED.** The construction and the idea match the emblem of **Dzen** (formerly Yandex Zen), a major content platform. Its emblem is a four-pointed star that its agency describes as "the space between four content cards", shown as four rounded tiles with the star in their gap ([Sulliwan Studio case study](https://medium.com/@sulliwan/how-we-made-a-visual-language-for-yandex-zen-4f6701e72ee)). The negative four-pointed star also reads as the generic AI "sparkle". **Concept 9 is dropped.**

## L3. Second exploration sheet (10 new concepts)

- **Date:** 2026-12-12
- **Goal:** 10 new, ownable concepts with no four-pointed stars, no four-tile constructions, and nothing resembling a known mark.
- **Prompt:**

> New round. Concept 9 is out: it is too close to an existing major brand whose emblem is a four-pointed star formed in the gap between four rounded tiles. Create one new image: another sheet of 10 brand-new, clearly different logo concepts for OmniRecord, same layout as the first sheet (5-by-2 grid of equal square cells on deep ink #0E0B1A, cells numbered 1 to 10 in small grey text top-left, the symbol large and centered with the wordmark "OmniRecord" small underneath in a modern geometric sans). Goal: ownable, simple, high-impact marks that look like nothing that already exists. One direction per concept: a solid circle (the recording light) sliced by one clean straight cut, recording and editing in one gesture; several tall 9:16 portrait rectangles overlapping into one; a ring broken into segments of different lengths around an empty center, many viewpoints around one stage; a lowercase o built from two offset shapes; a custom wordmark where one letter carries the idea, for example the dot of the i as a recording light; an O and R monogram sharing one continuous stroke; a shape that is half circle and half square, the raw clip becoming the finished post; a bold arc above a dot, a crowd watching one moment; a rounded portrait frame with a smaller offset frame inside, one cut out of many; a single bold geometric glyph of your own invention. Rules: flat vector, geometric, solid shapes, strong silhouette, legible at 16 pixels, must work in one color; marks in white or electric violet (#8B3DFF), at most three may use the sunset gradient (blue #3C5FCB to violet #943498 to coral #DA677A to orange #FA9452). Avoid: four-pointed stars, sparkles, four-tile or quarter-circle constructions, play-button triangles, film strips, camera or phone icons, music notes, headphones, vinyl, waveforms, microphones, brains, robots, lightning bolts, swooshes, globes, particle clouds, 3D, glows, shadows, textures, mockups, extra text, and anything resembling a well-known brand mark.

- **Output:** one 5 × 2 sheet. Not downloaded (still in the ChatGPT chat "Create OmniRecord Logos").
- **Review:**

| # | Concept | Verdict |
|---|---|---|
| 1 | **Solid disc sliced by one off-centre diagonal cut** | **Chosen.** One shape with three meanings: the O of Omni, the recording light, and the edit (the cut trims a sliver, like trimming a clip). Bold, single silhouette, readable at 16 px. |
| 2 | Three overlapping portrait rectangles | Generic, reads as a bar chart. |
| 3 | Segmented ring | Reads as a loading spinner or aperture. |
| 4 | O from two offset shapes | Reads as an S or a sync icon. |
| 5 | Wordmark with the i's dot as a recording light | Good companion idea for the wordmark. Kept as an option. |
| 6 | OR monogram, one stroke | Heavy, clunky. |
| 7 | Half circle, half square (gradient) | Elegant but generic (a tab or leaf shape). |
| 8 | Arch above a dot | Runner-up: strong silhouette, "a crowd watching one moment". |
| 9 | Portrait frame inside a frame | Reads as a SIM card or phone icon. |
| 10 | Gradient leaves | Reads as Z or S. |

- **Market check: PASSED, with a caveat.**
  - We searched the web and image results for solid circles cut by a diagonal line.
  - No known brand uses this exact mark.
  - The nearest marks are clearly different:
    - **Haas F1 Team**: a red disc with an italic H cut from two slashes and a bar.
    - **Function Health**: a disc of horizontal stripes.
    - **Uber's 2016 app icon**: a line entering a circle from its edge.
  - Generic "split circle" stock templates exist.
  - **Caveat:** this is not a legal trademark search. A shape this simple can never be guaranteed unique, so run a figurative search (EUIPO TMview or the WIPO Global Brand Database image search) before any commercial use beyond the hackathon.

## Built from L3 #1 (hand-built, not generated)

**Approved by the user on 2026-12-12** as the OmniRecord mark.

The mark is pure geometry, so it is rebuilt exactly from its construction rather than traced from the raster. Construction (`logo/build_mark.py`):
- **Disc:** diameter 100 in a 100 × 100 box.
- **Cut:** one straight gap at 112° (running from top-right down to bottom-left).
- **Offset:** the gap's centre line sits 0.39 r right of centre.
- **Gap width:** 0.10 r for the logo, widened to 0.16 r for the favicon so it survives at 16 px.
- **Gradient:** runs top-left to bottom-right: `#3C5FCB` → `#943498` (40%) → `#DA677A` (72%) → `#FA9452`.

| File | What |
|---|---|
| `logo/mark-{white,violet,ink,gradient}.svg` | Master marks, transparent background (225–499 bytes each) |
| `logo/mark-{white,violet,ink,gradient}-1024.png` | Transparent 1024 px PNG exports |
| `favicon/favicon.svg`, `favicon/favicon-{16,32,48}.png`, `favicon/favicon.ico` | Favicons (wider gap) |
| `favicon/app-icon.svg`, `favicon/icon-512.png`, `favicon/apple-touch-icon.png` | App icon: gradient mark on ink |

PNGs are rendered from the SVGs with headless Chrome; the small sizes are downscaled from 1024 px with Lanczos.

## Concert stills for the web page and the demo data (2026-12-12)

Generated with GPT image generation in the ChatGPT desktop app (model shown in the app: GPT-6.2), as contact sheets that `generated/split_sheet.py` cuts into panels and saves as WebP. All scenes are generic and anonymous: people only from behind or as silhouettes, no readable text, logos or brands. They replace the drawn `ConcertFrame` stand-ins.

| Sheet | Prompt (abridged to its subject; the full style line is shared) | Files |
|---|---|---|
| `generated/sheet-1.png` | Triptych of three vertical phone-video stills from inside an arena crowd at night: raised hands and phones under violet and blue light; a jumping crowd under magenta and coral beams with haze; a singer as a small backlit silhouette far away under orange and violet spots. | `clip-1…3.webp` |
| `generated/sheet-2.png` | 2 × 2 landscape photos: a label team's view from the side of the stage with a glowing desk; an open-air festival at dusk under a violet sunset; an artist's team backstage watching through a gap in black curtains; a sea of raised phones filming the stage. | `who-1…3.webp`, `clip-7…10.webp` |
| `generated/sheet-3.png` | Triptych of three more vertical phone stills (see the session log for the exact wording). | `clip-4…6.webp` |

Shared style line: "Photorealistic candid smartphone footage… Everyone is seen from behind or as silhouettes: no recognisable faces, no readable text, no logos, no brands, no screens showing content. Natural phone grain, slight motion blur, rich colour, not illustrated, not CGI."

Where they are used: `apps/web/public/img/` (hero clip frames, the Mix step, who it's for) and `apps/admin/public/demo/` (clip thumbnails and candidate posters in demo data).
