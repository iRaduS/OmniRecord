# Ingestion contract (v0.1 draft)

Ingestion is built by a colleague. It crawls the artist's social presence and delivers **persona cards** (finished, in the schema below) plus **fan-base facts**. Details will be defined together. This draft fixes the shape so both sides can start, and the persona card format matches what the swarm consumes ([SWARM.md](../SWARM.md)).

Signing, idempotency, retries and error shape follow [the common rules](README.md).

## 1. Request: `POST {INGESTION_URL}/v1/requests`

`Authorization: Bearer {INGESTION_API_KEY}`. Sent when an event is created (job `ingestion.request`). An organizer can resend it from the dashboard.

```json
{
  "contractVersion": "0.1",
  "requestId": "a6c2…",
  "event": { "id": "7d1e…", "title": "Live at Arena", "date": "2026-12-12", "city": "Bucharest" },
  "artist": {
    "name": "Artist Name",
    "handles": { "instagram": "artist", "tiktok": "artist", "youtube": "@artist", "spotify": "0OdUWJ0sBjDrqHygGUXeCF" }
  },
  "personaCount": 5,
  "language": "en",
  "callbackUrl": "https://<public-api>/v1/webhooks/ingestion"
}
```

→ `202 { "requestId": "…", "status": "queued" }`. A replay of a known `requestId` returns `200` with the current status.

## 2. Webhooks: `POST {callbackUrl}`

| `type` | `data` |
|---|---|
| `request.started` | `{}` |
| `personas.ready` | `{ "fanbase": FanbaseFacts, "personas": PersonaCard[] }` |
| `request.failed` | `{ "code": "…", "message": "…", "retryable": false }` |

A second `personas.ready` for the same request replaces the earlier set, as long as no render has been scored with it yet.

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
    { "url": "https://www.instagram.com/reel/…", "format": "reel", "durationS": 42,
      "views": 2100000, "likes": 180000, "comments": 2400, "postedAt": "2026-10-03" }
  ],
  "notes": "Live footage outperforms studio promo 3:1 on reels."
}
```

The swarm puts a short summary of these facts into each persona's context, and the dashboard shows them on the event's Personas tab.

## 5. Privacy rules

- Cards describe **segments, not people**: no handles, real names or photos of real fans, and no quotes that identify someone. `voiceSamples` should be paraphrased or synthesized in the segment's style.
- Collect only what the platforms' terms allow. Prefer official APIs and data from accounts that agreed to take part.

## 6. Fallback and mock

- `services/mocks/ingestion-mock` answers with a bundled set of hand-written archetypes (superfan, casual scroller, audio purist, aesthetic curator, rave kid, critic, first-timer, nostalgic fan, ported from `../swarm/personas`) after a short delay.
- If ingestion fails and `allowFallbackPersonas` is on, the event uses the same set and is marked `fallback` in the UI.

## 7. Open questions for the ingestion owner

1. Which platforms and signals are in scope for the hackathon (Instagram comments, captions, TikTok, Spotify listener geography)?
2. How long does a request take (minutes or hours)? Should it be triggered before the event day?
3. How are weights estimated (comment clustering, engagement share)?
4. Can fan-base facts be refreshed without replacing the personas?
