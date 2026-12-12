# Ingestion contract (v0.3)

**Changed in v0.3:** two more optional fields: `platformShares` on persona cards (§3) and `scrapedPlatforms` in the fan-base facts (§4).

**Changed in v0.2:** two optional additions to the fan-base facts (§4): `audience` and `topContent[].title`. Nothing was removed or renamed, so v0.1 producers and consumers keep working. The `contractVersion` in requests stays `0.1`, because OmniMix checks the same constant.

Ingestion turns the artist's social presence into **persona cards** (finished, in the schema below) and **fan-base facts**. The scraping scripts run **inside this repo**, in the Python analyzer, as the `ingestion.request` job ([ADR-0008](../decisions/0008-ingestion-in-repo.md)). The persona card format matches what the swarm consumes ([SWARM.md](../SWARM.md)).

For the POC this queue path **replaces** the HTTP request + webhook drafted earlier. Those shapes (`IngestionRequestSchema` with `callbackUrl`, `IngestionWebhookSchema`) stay in `packages/contracts` in case ingestion moves out to a service of its own, but nothing calls them.

Schemas: `packages/contracts/src/ingestion.ts` and `jobs.ts`, mirrored in Python by `services/analyzer/src/analyzer/ingestion/models.py`.

## 1. Request: the `ingestion.request` job

The organizer presses **Build personas** in the admin (`POST /v1/events/:id/ingestion`). The API inserts a `jobs` row, then publishes the job to `omnirecord.jobs` with routing key `ingestion.request`. Pressing the button again sends a new `requestId`.

The payload is `IngestionRequestPayloadSchema`: the ingestion request without `callbackUrl`.

```json
{
  "jobId": "0f8a…",
  "type": "ingestion.request",
  "attempt": 1,
  "correlationId": "event:7d1e…",
  "payload": {
    "contractVersion": "0.1",
    "requestId": "a6c2…",
    "event": { "id": "7d1e…", "title": "Live at Arena", "date": "2026-12-12", "city": "Bucharest" },
    "artist": {
      "name": "Artist Name",
      "handles": { "instagram": "artist", "tiktok": "@artist", "youtube": "https://www.youtube.com/@artist" }
    },
    "personaCount": 5,
    "language": "en"
  }
}
```

- **Handles.** Each value is a handle (`artist`, `@artist`) or a full profile URL. The analyzer turns them into profile URLs for the scrapers.
- **Who builds the personas.** The `ingestion` compose service consumes the job. `INGESTION_IMPL=stub` (the default) returns deterministic stand-in archetypes built from the request. `INGESTION_IMPL=scrapers` builds them from the artist's YouTube comments (`services/analyzer/src/analyzer/ingestion/scrapers/`).
- **Retries.** Temporary failures are retried after 10 s, 60 s, 5 min and 5 min. After the fifth attempt the job fails.
- **Time limit.** A scrape may take minutes. It runs on a worker thread, so heartbeats keep flowing, but RabbitMQ's `consumer_timeout` (30 min) caps a single attempt.

## 2. Result: `results.analyzer.ingestion.request`

The analyzer publishes one message on `omnirecord.events` per finished job, with the job's `jobId` and `correlationId` (`AnalyzerResultMessageSchema`). The `result` is an `IngestionResult`:

| `status` | Fields | Job row |
|---|---|---|
| `ready` | `requestId`, `source` (`stub` or `scrapers`), `rawKeys`, `fanbase: FanbaseFacts`, `personas: PersonaCard[]` (1–12, unique keys) | `done` |
| `failed` | `requestId`, `code`, `message`, `retryable` | `failed` |

```json
{
  "jobId": "0f8a…",
  "type": "ingestion.request",
  "attempt": 1,
  "correlationId": "event:7d1e…",
  "occurredAt": "2026-12-12T15:04:05Z",
  "result": {
    "status": "ready",
    "requestId": "a6c2…",
    "source": "scrapers",
    "rawKeys": ["ingestion/a6c2…/raw/youtube/comments-0001.json"],
    "fanbase": { "artist": "Artist Name", "collectedAt": "2026-12-12T15:04:00Z" },
    "personas": [{ "key": "rave-kid", "…": "…" }]
  }
}
```

- **`ready`** carries the same `{ fanbase, personas }` as the old `personas.ready` webhook. Before publishing, the analyzer:
  - keeps the `personaCount` heaviest personas
  - renormalizes the weights to sum to 1
  - runs the privacy check (§5)
- **`failed`** is what the organizer sees. Codes so far:
  - `invalid_payload`
  - `not_implemented` (the selected builder doesn't exist)
  - `invalid_personas`
  - `privacy_check_failed`
  - `scraper_error`
  - `retries_exhausted`
  - from the scrapers: `youtube_link_required`, `channel_not_found`, `no_comments`, `no_audience`, `quota_exceeded`, `youtube_refused`, `youtube_unavailable`, `tiktok_refused`, `tiktok_unavailable`, `instagram_refused`, `instagram_unavailable`, `scraper_credit_used`, `not_configured`, `ai_not_available`, `ai_incomplete`

  `retryable: true` means pressing the button again may help. Failed jobs are also copied to `jobs.ingestion.request.dlq`.
- **A newer `ready` replaces the earlier set** for the event, as long as no render has been scored with it yet.

### Storage

Everything for one request lives under `ingestion/{requestId}/` in the bucket:

| Key | What |
|---|---|
| `request.json` | the job payload |
| `raw/…` | whatever the scrapers saved (`rawKeys` lists it). May hold fans' names and comments: it stays in the bucket |
| `result.json` | the `ready` result. A redelivered job republishes it instead of scraping again |

## 3. PersonaCard

```json
{
  "key": "rave-kid",
  "name": "Rave Kid",
  "tagline": "Lives for the drop, festivals every summer",
  "weight": 0.25,
  "ageRange": "18-26",
  "locales": ["en-GB", "ro-RO"],
  "platforms": ["instagram", "tiktok"],
  "traits": { "openness": 8, "conscientiousness": 3, "extraversion": 9, "agreeableness": 7, "neuroticism": 5 },
  "values": ["energy", "freedom", "community"],
  "humor": "chaotic, emoji-heavy",
  "aesthetic": "strobes, lasers, sweaty crowds",
  "attentionSpanSeconds": 6,
  "hooksThatWork": ["the drop", "crowd jumping", "light shows synced to music"],
  "scrollAwayTriggers": ["slow parts that drag", "static wide shots", "low energy"],
  "shareTriggers": ["drops that hit", "moments to tag friends for the next show"],
  "voiceSamples": ["THE DROP 🔥🔥", "need to be in this crowd asap"],
  "followsArtistFor": ["live energy", "new music drops"],
  "favoriteSongs": ["…"],
  "evidence": ["412 comments on 2026 tour posts; most frequent themes: drop, crowd, lights"]
}
```

| Field | Rule |
|---|---|
| `key` | unique within the set, kebab-case |
| `weight` | share of the fan base this persona represents, 0–1. The set's weights should sum to 1; we renormalize if they don't. |
| `traits` | Big Five, 1–10 |
| `platformShares` | this segment's share of the audience on each platform, such as `{ "youtube": 0.14, "tiktok": 0.47 }`. Only when several platforms were read |
| `attentionSpanSeconds` | how long this persona gives a video to hook them |
| `evidence` | where the card came from, in aggregate terms. Shown to organizers so they can trust or reject a persona. |

Required: `key`, `name`, `tagline`, `weight`, `hooksThatWork`, `scrollAwayTriggers`, `shareTriggers`, `voiceSamples`. Everything else is optional but improves the role-play.

## 4. FanbaseFacts

```json
{
  "artist": "Artist Name",
  "collectedAt": "2026-12-12T10:00:00Z",
  "followers": { "instagram": 1200000, "tiktok": 800000 },
  "engagementRate": { "instagram": 0.043 },
  "topCountries": [{ "code": "GB", "share": 0.31 }, { "code": "RO", "share": 0.12 }],
  "ageBuckets": [{ "range": "18-24", "share": 0.38 }, { "range": "25-34", "share": 0.41 }],
  "topContent": [
    { "url": "https://www.instagram.com/reel/…", "title": "Live at Arena", "format": "reel", "durationS": 42,
      "views": 2100000, "likes": 180000, "comments": 2400, "postedAt": "2026-10-03" }
  ],
  "audience": { "peopleFound": 2053, "peopleRead": 300, "fans": 213, "justLikeTheSong": 39, "critics": 9, "unclear": 39 },
  "notes": "Almost half are here for the artist more than for any song."
}
```

| Field | Rule |
|---|---|
| `audience` | Who was read, in people. `fans` gave a reason to be here, and persona weights are shares of them. `fans`, `justLikeTheSong`, `critics` and `unclear` add up to `peopleRead` |
| `topContent[].title` | Only for the artist's own posts: the title of a fan's upload may hold a name |
| `scrapedPlatforms` | platforms read with a scraping service instead of their API, for the demo only ([ADR-0010](../decisions/0010-tiktok-through-a-scraper-for-the-demo.md)). The Personas tab says so |
| `notes` | A short summary of who the audience is. The Personas tab shows it above the facts |

The swarm puts a short summary of these facts into each persona's context, and the dashboard shows them on the event's Personas tab.

## 5. Privacy rules

- **Cards describe segments, not people.**
  - No handles, real names or photos of real fans, and no quotes that identify someone.
  - `voiceSamples` are paraphrased or synthesized in the segment's style.
  - The analyzer refuses cards whose text holds an @mention (other than the artist's own handles), an email address or a link (`privacy_check_failed`). It can't detect names, so the scrapers must never copy them in.
- **Raw data stays in S3** under `ingestion/{requestId}/raw/`. It is never logged and never put in a card. It is never sent to a third party either, with one exception: an AI reads the comments, without their authors ([ADR-0009](../decisions/0009-audience-review-in-ingestion.md)). Unexpected scraper errors are reported by exception type and line only, because their messages may quote scraped text.
- **LLM calls from the scrapers** only go through `scrapers/audience/backends`, and `REVIEW_BACKEND` picks the model's provider (ADR-0009).
- **Collect only what the platforms' terms allow.** Prefer official APIs and data from accounts that agreed to take part. One exception, off by default and for the demo only: TikTok and Instagram through a scraping service ([ADR-0010](../decisions/0010-tiktok-through-a-scraper-for-the-demo.md)).

## 6. Stub and fallback

- **The stub** (`INGESTION_IMPL=stub`, `services/analyzer/src/analyzer/ingestion/stub.py`) answers with up to 12 hand-written archetypes: superfan, casual scroller, rave kid, audio purist, aesthetic curator, local pride, first-timer, nostalgic fan, critic, dance challenger, backstage curious and sing-along.
  - Weights come from a hash of the artist's name.
  - Their evidence and the fan-base notes say nothing was scraped.
  - The whole flow works before the scrapers exist.
- **`services/mocks/ingestion-mock`** belonged to the HTTP path. It is no longer needed.
- **Fallback.** If ingestion fails and `allowFallbackPersonas` is on, the event uses the bundled default set and is marked `fallback` in the UI.

## 7. How the scrapers build personas

| Question | Answer |
|---|---|
| Platforms | YouTube comments, on the artist's videos and on fans' concert videos. TikTok and Instagram comments on the artist's own posts, when `TIKTOK_SOURCE` and `INSTAGRAM_SOURCE` are on |
| Time per request | About 2 minutes for 300 people, about 8 for 2,400. TikTok and Instagram add about a minute each |
| Weights | Each person is one vote, split between the kinds of fan they are. A card's weight is its share of those votes. Platforms count the same, however many comments each has |
| LLM | Yes, see [ADR-0009](../decisions/0009-audience-review-in-ingestion.md) |
| What is known and what is guessed | Weight, tagline and evidence come from what people wrote. Hooks, scroll-away and share triggers are the AI's estimate. Age and attention span are left out, because comments don't show them |

Still open: can fan-base facts be refreshed without replacing the personas?
