# Persona scrapers

Reads what an artist's fans write on YouTube, and on TikTok and Instagram for the demo, and turns it into persona cards: who is in the audience, how big each group is, and what that group would want from a concert video.

```
artist + links
  → collecting/ collect the comments of each platform and group them by person
  → audience/   an AI says what kind of fan each person is; code counts; the AI describes the groups
  → convert.py  persona cards and fan-base facts
```

The host calls one function, `build_personas(request, raw)` in `pipeline.py`. Around it, the host already does the rest: the queue, retries, S3, validation, trimming to `personaCount`, the privacy check and the result message.

Code handles facts and the AI handles meaning. There are no word lists, name lists or rules for one artist or language.

## Run it

Without RabbitMQ or S3, from `services/analyzer`:

```bash
uv run python -m analyzer.ingestion --artist "Artist Name" --youtube @artist --impl scrapers
```

It prints the JSON the API will receive and keeps the raw data in `.ingestion-runs/<requestId>/` (gitignored, it holds real comments). Leave out `--impl scrapers` for the stub.

For the whole flow, set `INGESTION_IMPL=scrapers` in the root `.env`, start the stack and `uv run python -m analyzer`, then press **Build personas** in the admin.

One run takes about 2 minutes for 300 people. It uses about 60 of YouTube's 10,000 daily units, and 2 of its separate 100 daily searches.

**How sure the shares are** depends on how many people are read, and only about 6 in 10 say why they are here. A group's share can be off by about 12 points with 100 people, 7 with 300, and 3 with everyone (about 2,000). So with few people, the biggest group can change between two runs. Each person has a fixed place in the line, so a second run reads mostly the same people.

## Settings

In the root `.env`. The rest, with their defaults, are in `settings.py`.

| Setting | Meaning |
|---|---|
| `YOUTUBE_API_KEY` | from a Google Cloud project with the YouTube Data API v3 turned on |
| `ANON_SALT` | turns commenter ids into hashes; any long random text, but keep it the same |
| `REVIEW_BACKEND` | `codex`: the local Codex CLI with its own sign-in, only when the analyzer runs on the host. `anthropic`: needs `ANTHROPIC_API_KEY`. `openai`: needs `OPENAI_API_KEY`, default model `gpt-6-luna`. Both also work in containers |
| `REVIEW_MODEL` | empty for the backend's default |
| `REVIEW_PEOPLE` | how many people the AI reads from each platform, picked at random; 0 reads everyone |
| `TIKTOK_SOURCE`, `INSTAGRAM_SOURCE` | `apify` also reads the artist's page there with a scraping service, for the demo only ([ADR-0010](../../../../../../docs/decisions/0010-tiktok-through-a-scraper-for-the-demo.md)); `off` by default |
| `APIFY_TOKEN` | needed for both; one press costs about $0.41 for TikTok and $0.64 for Instagram |

## How it works

**Collecting** (`collecting/`), for YouTube:
1. Find the channel and list its latest videos.
2. Pick the ones people talk about most: half from the last 24 months, the rest from any time.
3. Search for concert videos on other channels. One counts only with a fact that proves it is this artist: it tags them, names one of their songs, or comes from an uploader who has another proven video.
4. Read the comments. Drop the artist's own, empty ones, repeats by the same person, and those with links or phone numbers. Mask emails, links and @mentions. Replace the author's id with a salted hash.

On TikTok, one run lists the artist's latest videos and a second one reads the comments of the 10 most discussed. Instagram works the same way: few comments from the 15 most discussed posts. There is no search for concert videos on either. If a platform fails, the job tries once more and then goes on without it.

**Reading** (`audience/`)
1. The AI gives each person up to 3 of the 30 fan types in `fan_types.yaml`, each with the comment that shows it, or says why none fits. Types are plain definitions, without example comments.
2. Code counts. Each person is one vote, split between their types. The types belong to groups, and five of those are the audience. Platforms count the same, however many comments each has.
3. The AI describes each group: who they are, how they sound, what hooks them, what makes them leave or share.

What is **known** comes from comments: weight, tagline, evidence. The hooks and triggers are the AI's **estimate**, and the cards say so.

## Privacy

- The AI gets comment texts, video titles and a number per person. Never a name, channel, picture, id or hash ([ADR-0009](../../../../../../docs/decisions/0009-audience-review-in-ingestion.md)).
- A name typed inside a sentence can remain in the text. That is a known limit.
- No comment ends up in a card: sample lines are invented, and lines that repeat a real comment are dropped.
- Logs hold counts, never content.

## When something fails

Raise `IngestionError(code, message, retryable=...)`: the organizer reads the message, so never put a fan's name or comment in it. With `retryable=True` the job is tried again after 10 s, 60 s, 5 min and 5 min.

**A retry never pays twice.** Collected comments and the AI's answers are saved under `raw/` as they arrive, and the next attempt continues from there.

| Code | Retried |
|---|---|
| `youtube_link_required`, `channel_not_found`, `no_comments`, `no_audience` | no |
| `quota_exceeded`, `youtube_refused`, `not_configured`, `ai_not_available` | no |
| `tiktok_refused`, `instagram_refused`, `scraper_credit_used` | no; only shown when no other platform could be read |
| `youtube_unavailable`, `tiktok_unavailable`, `instagram_unavailable`, `ai_incomplete` | yes |

RabbitMQ takes a job back after 30 minutes, so the review stops asking after 15 (`REVIEW_TIME_LIMIT_S`).

## Change or add something

- **A fan type or group:** edit `audience/fan_types.yaml` and raise `version`, so that older saved answers aren't mixed with new ones.
- **What the AI is told:** `audience/review.md` and `audience/describe.md`.
- **Check the AI against your own judgement:** `uv run python -m analyzer.ingestion.scrapers.audience <collected.json> --people 100 --check check.csv` writes a sheet with an empty column for your answers.
- **Another AI:** a class with `ask(instructions, data, schema)` in `audience/backends/`.
- **Another platform:** a `Collector` (`collecting/collectors/base.py`) and its limits in `collecting/collect.py`. Choosing posts and cleaning comments don't depend on the platform.

## Tests

`tests/scrapers/`, with a fake YouTube, a fake Apify, a fake AI and invented comments. Nothing goes over the network.

```bash
uv run ruff check . && uv run ruff format --check . && uv run pytest
```
