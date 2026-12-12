# Identity directions

Three directions, built as a Claude Design canvas: [OmniRecord identity directions](https://claude.ai/artifact/Fw9VxiBKVTx8UKRCUByUsr). The canvas is private to its owner until shared.

Each direction has four boards:
- **Identity:** wordmark, colour roles, type and live motion samples.
- **Presentation hero:** for `apps/web`.
- **Results screen:** for `apps/admin`. It is live: press Play, then Pick a video.
- **Fan upload screen:** for `apps/upload`.

A foundations board above the three directions holds what they all share.

All numbers on the boards are sample data from a seeded demo event. The artist ("Selene Arcade"), the organisation ("Northside Live") and the fans are fictional. Concert frames are drawn stand-ins for real fan footage.

## Shared by every direction

- **The mark:** the approved sliced disc (`design/brand/`).
- **The sunset gradient:** blue `#3C5FCB` → violet `#943498` → coral `#DA677A` → orange `#FA9452`. Used only for big moments: the logo, the FEO score, the winner reveal and the presentation hero.
- **Persona colours,** in this order, validated with the dataviz skill's checker (colour-blind ΔE ≥ 8, normal ΔE ≥ 15, 3:1 on the surface):

| Slot | Persona (demo) | Dark | Light |
|---|---|---|---|
| 1 | Rave Kid | `#16A58F` | `#0E8C79` |
| 2 | Superfan | `#4F7BF0` | `#3563D9` |
| 3 | Casual Scroller | `#E2742E` | `#C8611F` |
| 4 | Audio Purist | `#9275F0` | `#7650E0` |
| 5 | Aesthetic Curator | `#C29317` | `#9C7406` |
| 6 | (next persona) | `#D9469A` | `#C2307F` |

Results:
- Dark, on `#120E1F` and on burgundy `#1A0F1C`: worst colour-blind ΔE 17.1, worst normal ΔE 21.4.
- Light, on `#FBF7FF`: worst colour-blind ΔE 13.0, worst normal ΔE 21.2.

- **Persona sigils:** each persona is the brand disc cut at its own angle and position. Every persona that ingestion sends gets one generated from its key. Colour never stands alone: a sigil and the name always come with it.
- **The reel's interaction rules,** each tied to a concrete moment:
  - **Pulse to confirm:** the clip ✓.
  - **Expand the same element:** a candidate card grows into its detail view.
  - **Blur cross-fade:** upload turns into ✓.
  - **Rubber band past the edge:** lists stretch, then settle.
  - **Mask reveals:** headlines and the score rise from behind a line.
  - **Stage the focus:** picking a winner dims the others.
  - **Less motion on frequent actions:** tables, filters and navigation stay instant.
  - **Fitts's and Hick's laws:** big thumb-zone buttons and one decision per screen on upload.
  - **Doherty threshold:** optimistic updates under 400 ms.

## A. Afterglow (cinematic)

The feeling right after the lights go up.
- **Look:** dark aubergine night (`#0E0818`), violet actions, lilac links, burgundy warm panels. The sunset gradient behaves like stage light (radial blooms, the score), and footage leads.
- **Type:** Bricolage Grotesque for display, Instrument Sans for the interface.
- **Motion:** slow and fluid, 600–900 ms, expo out. Blooms breathe; clips gather into the winning frame on load.
- **Results:** three tall candidate columns, each with poster, score, breakdown, radar, retention and its top comment. Below them, persona verdict cards, the editor's notes and the credits.
- **Strength:** the most immersive and the closest to the GTA VI sunset-night mood.
- **Trade-off:** density. The results screen is long, and comparing exact numbers across candidates takes scrolling.

## B. Cutline (precise)

An instrument for the edit.
- **Look:** near-black ink (`#0B0A0F`) with hairlines, violet as the one active colour, burgundy for live and REC states. The gradient appears only as a 2 px "cutline". The logo's 112° cut is the system's one gesture: slanted button ends and diagonal guides.
- **Type:** Archivo, condensed for numbers and headlines; Martian Mono only for timecodes and system data.
- **Motion:** stepped and exact, 120–240 ms. Swarm cells tick on as verdicts land; numbers step; panels wipe in along the cut.
- **Results:**
  - compact candidate cards
  - one overlaid retention chart for A, B and C, annotated where Casual Scroller leaves C at 0:06
  - a comparison table and a persona-by-candidate score table
  - small-multiple radars and a verdict list
- **Strength:** the strongest explainability and data density. The swarm grid makes the agents visible.
- **Trade-off:** colder. It sells less emotion on the presentation site and to fans.

## C. Encore (warm)

Warm, human and loud in the right places.
- **Look:** light first: lilac paper (`#FBF7FF`), ink text, burgundy actions, violet links. The sunset disc is a giant poster shape. The fan upload page uses a dark wine theme with rose actions.
- **Type:** Anybody (variable width: expanded headlines, condensed numbers) with Onest for the interface.
- **Motion:** springy, with a small overshoot. Headlines widen as they arrive (a "crowd swell"); upload fills the disc, then the ✓ pops.
- **Results:** a spotlight layout. The winner gets a large card; the runners-up sit in a narrow column; persona verdicts are big quote cards; a burgundy credits band closes the page.
- **Strength:** the warmest and most fan-centred, and it shows the light theme.
- **Trade-off:** the least "AI instrument", with less room for side-by-side comparison. The expanded display face needs care at small sizes.

## Decision

**Encore was chosen on 2026-12-12.** Its rules, tokens and both themes are in [docs/DESIGN.md](../DESIGN.md). The canvas gained a board showing the light and dark themes side by side (`C: theme, light and dark`). The build session's prompt is in [BUILD_PROMPT.md](BUILD_PROMPT.md).
