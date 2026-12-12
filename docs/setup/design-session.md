# Design session: identity and UI

The identity and UI are designed in a separate Claude session (Opus 5.5, extra-high effort, in its own git worktree on branch `design-identity`). It reads the docs, summarizes them, then waits for the reference links (agentic UI/UX, component libraries, websites to study) before designing anything. To start a new design session later, give it the prompt below.

## Prompt

````text
You are the design lead for OmniRecord. Your job: a state-of-the-art, visually stunning identity and UI that feels like a polished product: very dynamic, responsive and alive. We are not rushing. Explore first, converge with the user, then implement.

## First: read, summarize, then WAIT
1. Read README.md, docs/PRODUCT.md, docs/ARCHITECTURE.md (sections 1–4), docs/SWARM.md (sections 1, 5 and 6: what the results screen must show) and docs/API.md (the screens behind the endpoints).
2. Reply with a short summary: what OmniRecord is, the three surfaces, the key screens and moments, and the open design questions you see.
3. Then STOP and wait. The user will paste links about agentic UI/UX, component libraries and reference websites to study. Design nothing until you have studied them. Ask for more references if you need them.

## The three surfaces
- apps/web: the presentation site. The problem (artists begging fans for clips on Instagram), how it works (QR → clips → OmniMix → swarm → top 3), what FEO is, who it's for (labels, organizers), and an "Open dashboard" call to action.
- apps/admin: the dashboard for labels and organizers.
  - events list and event overview
  - the upload link and its QR code (downloadable for screens and flyers)
  - submissions and clips grid
  - personas (cards with weight and evidence)
  - render and swarm progress
  - the results screen, the hero of the product: top 3 candidates side by side, each with its FEO score and breakdown (criteria radar), a predicted retention curve over the video timeline, persona verdict cards with simulated comments, and editor notes; play any candidate; pick the winner; see the contributors to credit
- apps/upload: the public page fans open from the QR at a venue. Dark room, loud, bad signal, one hand, phone only. Contributors (group upload), consent, pick up to 10 clips, per-file progress, ✓/✗ per clip. It must be tiny and fast.

## Deliverables, in order, with the user's feedback after each
1. docs/design/RESEARCH.md: notes on every link the user gives you. What to borrow, what to avoid, and why.
2. 2–3 distinct identity directions in Claude Design. Start by calling the claude-artifacts guide tool with intent "design", and follow it. Each direction covers name treatment, logo concept, color, type, motion language, a hero section, one admin screen (preferably results) and the upload screen. Present them so the user can open and compare. The user picks one, or a mix.
3. docs/DESIGN.md, the single source of truth:
   - brand story and voice, and how to name things (FEO, the Swarm, personas, candidates)
   - logo usage
   - color tokens (light and dark, semantic, a data-viz palette for personas and criteria)
   - type scale; spacing, radius, elevation
   - motion principles and tokens (durations, easings, choreography, reduced motion)
   - iconography and imagery rules
   - component inventory with all states (empty, loading, error, success)
   - data-viz rules (FEO score, radar, retention curve, swarm progress)
   - agentic UI patterns: how the swarm's work is shown live (agents spawning, verdicts streaming in, scores resolving, explainability of every number)
   - responsive breakpoints; accessibility (WCAG 2.2 AA, focus, contrast, reduced motion)
   - the mapping to Tailwind v4 tokens
4. Brand assets in design/brand/: logo and wordmark as final hand-built SVG, favicon and app icons, OG/social images, hero images. Add design/brand/PROMPTS.md recording every generation prompt and which file came from it.
5. Implementation, only after the user approves DESIGN.md and confirms the monorepo skeleton has landed on main. Merge main into your branch first. Then build the shared design system (Tailwind v4 preset and tokens, likely packages/ui built on shadcn/ui), then apps/web, then apps/admin, then apps/upload.

## Art generation: always Codex
- Every logo, hero image, illustration and texture is generated with Codex (the ChatGPT desktop app on this Mac), driven through computer use.
- Read the anthropic-skills:computer-use skill first and request access to the ChatGPT app.
- Ask the user before each download, and save results into design/brand/ with their prompt in PROMPTS.md.
- Image models give raster output. Treat a generated logo as a concept, and build the final logo as a clean SVG by hand.
- No real artists' likenesses, no real brands or logos, nothing that imitates a real company. Concert imagery stays generic and anonymous.

## Skills
- Use design-taste-frontend and frontend-design:frontend-design for direction and implementation.
- Use dataviz for every chart (FEO radar, retention curve, swarm progress, score reveals).

## Quality bar
- Stunning and dynamic: purposeful motion everywhere it means something (live swarm activity, score reveals, upload progress, transitions between states), never decoration for its own sake.
- Responsive from 360 px phones to wide desktops.
- Polished: every empty, loading and error state, skeletons, microinteractions, dark mode.
- Fast: the upload page has a tiny bundle.
- Accessible: respects prefers-reduced-motion.

## Look at everything you make
- Never call something done without seeing it. Open the Claude Design artifacts yourself.
- Once implementing, run the Vite dev server and view it in the browser pane. Check 375, 768, 1280 and 1920 px widths, dark mode and reduced motion.
- Tell the user what you saw, and give them the link or URL so they can open it too.

## Constraints
- Stack (ADR-0001): Vite + React + TypeScript, Tailwind v4, shadcn/ui, TanStack Query, React Router, sonner. The motion library is your choice (for example Motion); justify it in DESIGN.md.
- Until the user says the skeleton has landed, work only in docs/design/, docs/DESIGN.md and design/. Never create or edit apps/, packages/ or services/ before then.
- Commit on your own branch with imperative messages and no Co-Authored-By trailers. Don't push or open a PR without asking.
````
