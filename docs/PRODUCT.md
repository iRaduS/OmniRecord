# Product

## 1. Problem

Artists rely on fan footage. After a show they post "send us your clips" and use what comes back for Instagram reels, music videos and promo material. Today that process is broken:

- **Collection is chaotic.** Clips arrive by DM, mail and file-transfer links, with no metadata and no record of consent.
- **Editing does not scale.** A show produces 50 to 200 usable clips. Someone has to watch all of them and cut by hand.
- **Feed performance is a guess.** Nobody knows whether an edit will hold the artist's audience until it is posted. By then the moment has passed.

## 2. What we build

OmniRecord is a platform for **record labels, festival and concert organizers, and artist teams**:

1. A **collection channel**: a secure link and QR code per event, where fans upload short clips with consent.
2. **OmniMix-1**: our model that edits the clip pool into several candidate 3-minute mashups (built by a colleague; we integrate it).
3. **The Swarm**: AI agents that role-play the artist's real fan personas, watch every candidate and score it. This is **FEO, Feed Engine Optimization**: optimizing a video for how a specific audience's feed will receive it, the way SEO optimizes a page for a search engine.
4. A **review screen** where the organizer compares the top candidates and picks one.

## 3. Users and roles

| Role | Who | Can |
|---|---|---|
| **Organization** | A record label, organizer or artist team | Owns its events and every piece of data in them. Nobody else sees them. |
| **Owner / admin** | Staff of the organization | Manage members, create events, configure the swarm, pick winners |
| **Member** | Staff of the organization | View events, uploads and results; exclude clips |
| **Contributor (fan)** | Anyone with the event's link | Upload clips to that one event. Cannot see anything else. |
| **OmniMix-1** | External system | Receives render jobs, returns candidate videos |
| **Ingestion** | External system | Receives artist handles, returns persona cards and fan-base facts |

## 4. Core flows

### 4.1 Organizer creates an event

1. Signs in to the dashboard (email + password).
2. Creates the event: artist (name + social handles), event name, venue, city, date.
3. Uploads the **song** that the mashup is built on. This is required.
4. Optionally tunes the swarm: number of personas (default 5), how many winners to show (default 3), criteria weights.
5. Publishes the **upload link**. The dashboard shows the URL and a QR code as PNG/SVG for screens, flyers and wristbands.
6. As soon as the event exists, **ingestion starts** in the background and personas arrive later.

### 4.2 Fan uploads clips

1. Scans the QR code and lands on a mobile page showing the artist, venue and date.
2. Adds themselves (name, email). For a **group upload**, adds friends as co-contributors; everyone in the group is credited for every clip in that submission.
3. Accepts the consent text (rights to use the footage, processing by automated systems including AI models).
4. Picks up to 10 clips from the camera roll or records new ones. The page rejects clips over **15 seconds** before uploading.
5. Watches per-file progress. Each clip is then checked on the server and shows ✓ or ✗ with a reason.
6. Sees a thank-you screen.

### 4.3 Rendering and scoring (automatic once started)

1. The organizer clicks **Generate** when enough clips are in (configurable, default 20 ready clips) and the personas are ready.
2. OmniRecord sends the clip pool and the songs to OmniMix-1, which returns N candidate mashups of about 3 minutes. With several songs it orders them, plays a section of each and mixes the transitions like a DJ. It may leave clips out.
3. Each candidate is analyzed once (cuts, picture and sound quality, energy, beat sync) and described once, shot by shot.
4. The swarm spawns one agent run per persona per candidate. Each agent reacts in character: when it would scroll away, what it would feel, share and comment, and a score per criterion.
5. Scores are combined into an FEO score out of 100 per candidate, and candidates are ranked.

### 4.4 Organizer picks the winner

1. Sees the **top 3** side by side, each with:
   - an FEO score with its breakdown
   - a predicted retention curve over the video
   - each persona's verdict and simulated comment
   - the editor's notes on craft
2. Plays any candidate and picks one.
3. Downloads the winner, plus the list of contributors whose clips appear in it, for crediting.

## 5. FEO in one paragraph

Each persona is a slice of the artist's real audience, with a **weight** equal to its share of the fan base. A persona agent judges a candidate on behaviour (how long it keeps watching, whether it would share) and on taste, scoring criteria such as hook, energy, emotion, artist presence, crowd vibe, sound, picture and shareability. The FEO score blends three things: the weighted absolute appeal across personas, a relative rank among this event's candidates, and the editor's craft score. Exact formulas are in [SWARM.md](SWARM.md).

## 6. Requirements

### Functional

| ID | Requirement |
|---|---|
| FR-1 | Organizations with members (owner, admin, member). Org data is isolated. |
| FR-2 | An event has one artist (single headliner in the POC) and exactly one required song track. |
| FR-3 | Each event has one or more upload links with unguessable tokens. A link can be paused, revoked and given open/close times. The QR code can be downloaded again at any time. |
| FR-4 | A submission holds 1 to 10 contributors (name + email, one primary) and 1 to 10 clips. |
| FR-5 | A clip must be at most 15.0 s (checked in the browser and authoritatively on the server), at most 200 MB, and a video container we can decode (mp4, mov, webm). |
| FR-6 | Consent: the versioned consent text, acceptance time, a salted IP hash and the user agent are stored per submission. |
| FR-7 | Organizers can browse, play and exclude clips. Excluded clips are never sent to OmniMix. |
| FR-8 | Persona cards and fan-base facts come from ingestion. Organizers can disable personas and adjust weights. |
| FR-9 | A render sends a snapshot of the ready, non-excluded clips and the track to OmniMix and receives N candidates. |
| FR-10 | The swarm scores every candidate with P personas. P (default 5) and top-K (default 3) are configurable per event. |
| FR-11 | The review screen shows the top-K with FEO score, breakdown, retention curve, verdicts and comments, and records the organizer's pick. |
| FR-12 | The presentation site explains the product and links to the dashboard. |

### Non-functional

- **Security:** private bucket, short-lived presigned URLs, HMAC-signed webhooks, rate-limited public endpoints, tenant isolation tested.
- **Privacy:** no fan PII in LLM prompts or logs. Emails are visible only to members of the organization that owns the event.
- **Mobile first:** the upload page must work on a phone at a venue with poor signal: small bundle, resumable per-file retries.
- **Observability:** every job has a status row; every LLM call records its backend, model, latency and token usage.
- **Portability:** everything runs with docker compose on a laptop or the Mac mini, configured only through environment variables.

## 7. POC scope

**In:** everything in section 6.

**Out (later):**
- multiple headliners per event, and more than 4 songs per event
- publishing to Instagram or TikTok, and pulling real post metrics back to recalibrate FEO
- fan accounts, email verification, CAPTCHA
- automatic moderation (NSFW, faces of minors); the organizer excludes clips by hand
- invitations by email (members are added by email address directly in the POC)
- billing, i18n, native apps

## 8. Glossary

| Term | Meaning |
|---|---|
| **Event** | One show of one artist. It owns a track, upload links, submissions and renders. |
| **Track** | A song the mashup is built on. An event has 1 to 4; each plays in every candidate. At least one is required for rendering. |
| **Upload link** | The secret URL behind the QR code. It only allows creating submissions for its event. |
| **Submission** | One upload session by a fan or a group: its contributors, its consent record and its clips. |
| **Contributor** | A person credited on a submission (name + email). |
| **Clip** | One fan video, at most 15 s. |
| **Render job** | One OmniMix-1 run over a snapshot of clips. It produces N candidates. |
| **Candidate** | One generated mashup of about 3 minutes. |
| **EDL** | Edit decision list: OmniMix's shot list saying which clip appears when. We use it for analysis and crediting. |
| **Persona** | A card describing one audience segment of the artist: taste, triggers, voice, weight. |
| **Persona agent** | One LLM run that role-plays a persona while watching one candidate. |
| **Verdict** | A persona agent's structured reaction: watch time, moments, criteria scores, share intent, comment. |
| **Dossier** | The analyzer's measurements of a candidate (cuts, quality, audio energy, beat sync, keyframes). |
| **Perception** | A shot-by-shot description of a candidate, made once and shared by all personas. |
| **FEO score** | A candidate's 0–100 score for how well the artist's audience will receive it. |
