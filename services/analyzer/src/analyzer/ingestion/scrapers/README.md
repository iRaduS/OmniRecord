# Persona scrapers

This folder is yours. Your scripts read an artist's YouTube, Instagram and TikTok and turn what they find into **fan personas**: segments of the audience that the swarm role-plays when it scores mashups.

Everything around the scripts already exists:
- the organizer's button in the admin
- the RabbitMQ job (`ingestion.request`), with retries and backoff
- S3 storage for raw data
- validation against the contract
- the result message the API consumes

You fill in **one function**.

## The function

`pipeline.py`:

```python
def build_personas(request: IngestionRequest, raw: RawStore) -> PersonaSet:
    """Scrape the artist's platforms and return the fan personas."""
```

Put the platform scripts next to it and call them from `build_personas`:

```
scrapers/
  pipeline.py      build_personas: calls the three below, then builds the personas
  youtube.py       your YouTube script
  instagram.py     your Instagram script
  tiktok.py        your TikTok script
```

Split it differently if you like. Only `build_personas` in `pipeline.py` is called.

## What you receive

`request` (`analyzer/ingestion/models.py`):

| Field | Example |
|---|---|
| `request.artist.name` | `"Paper Lanterns"` |
| `request.links.youtube` | `"https://www.youtube.com/@paperlanterns"`, or `None` |
| `request.links.instagram` | `"https://www.instagram.com/paperlanterns/"`, or `None` |
| `request.links.tiktok` | `"https://www.tiktok.com/@paperlanterns"`, or `None` |
| `request.artist.handles` | what the organizer typed, before it became a URL |
| `request.persona_count` | how many personas to return, 1 to 12 |
| `request.language` | language for persona text, e.g. `"en"` |
| `request.event.title`, `.city`, `.date` | the event, for context |
| `request.request_id` | unique per button press |

`raw` keeps what you scraped. Each call uploads at once to `ingestion/<requestId>/raw/<name>` in S3:

```python
raw.save_json("youtube/comments-0001.json", comments)
raw.save_bytes("tiktok/page-1.html", html, "text/html")
```

Names are lowercase letters, digits, `.`, `_`, `-` and `/`.

## What you return

A `PersonaSet`: facts about the audience, and one `PersonaCard` per segment. The fields are documented in [docs/contracts/ingestion.md](../../../../../../docs/contracts/ingestion.md) §3 and §4.

```python
from datetime import UTC, datetime
from analyzer.ingestion import FanbaseFacts, PersonaCard, PersonaSet

return PersonaSet(
    fanbase=FanbaseFacts(
        artist=request.artist.name,
        collected_at=datetime.now(UTC),
        followers={"youtube": 120_000, "tiktok": 80_000},
        top_countries=[{"code": "RO", "share": 0.4}],
        notes="Live clips outperform studio promo 3:1.",
    ),
    personas=[
        PersonaCard(
            key="rave-kid",  # kebab-case, unique in the set
            name="Rave Kid",
            tagline="Lives for the drop",
            weight=0.3,  # share of the audience, 0 to 1
            hooks_that_work=["the drop", "crowd jumping"],
            scroll_away_triggers=["slow intros"],
            share_triggers=["tagging friends for the next show"],
            voice_samples=["THE DROP", "need to be in this crowd"],  # paraphrased, never copied
            evidence=["412 comments on tour posts; top themes: drop, crowd, lights"],
        ),
        ...,
    ],
)
```

Attributes are snake_case in Python (`hooks_that_work`). They go out camelCase (`hooksThatWork`). A plain dict in the camelCase wire shape works too.

Then the host:
1. **Validates** the set against the contract. Errors name fields, never values.
2. **Keeps** the `persona_count` heaviest personas.
3. **Renormalizes** the weights so they sum to 1.
4. **Runs the privacy check:** no @mentions except the artist's own, no emails, no links in card text.

It also stores the result as `ingestion/<requestId>/result.json`, so a redelivered job doesn't scrape twice.

## Privacy rules

- **Personas are synthetic segments, not people.** No fan's name, handle, photo or identifying quote goes into a card. `voice_samples` are written in the segment's style. `evidence` speaks in aggregate.
- **Raw data stays in S3** under `ingestion/<requestId>/raw/`. Never log it and never print it. Never send it to a third party or an LLM.
- **Log progress, not content.** Write "fetched 412 comments", never the comments.
- **Exception messages can leak.** An unexpected exception is reported as its type and line only, because its message might quote scraped text. When you want the organizer to see a reason, raise `IngestionError` with a message you wrote.
- **Use official APIs where they exist.** Collect only what the platforms' terms allow.

## Failing

```python
from analyzer.ingestion import IngestionError

raise IngestionError("account_not_found", "No TikTok account for this handle.")
raise IngestionError("rate_limited", "YouTube quota used up.", retryable=True)
```

- **Not retryable:** the job ends with `failed` and the organizer sees your message.
- **`retryable=True`:** the job is retried after 10 s, 60 s, 5 min and 5 min. Then it fails.
- **Any other exception:** retried the same way, then reported as `scraper_error`.

## Long scrapes

The job runs on a worker thread of its own, so RabbitMQ heartbeats keep flowing however long it takes. Ingestion has its own compose service (`ingestion`), so a scrape never holds up clip probing.

RabbitMQ gives a job **30 minutes** to finish (`consumer_timeout`). After that the job is redelivered. Put timeouts on every HTTP call, and stop before 25 minutes.

## Running it locally

No RabbitMQ or S3 needed. From `services/analyzer`:

```bash
uv run python -m analyzer.ingestion --artist "Paper Lanterns" --youtube @paperlanterns --instagram paperlanterns --tiktok @paperlanterns --count 5 --impl scrapers
```

The command:
- prints the exact JSON the API will receive
- saves raw data under `.ingestion-runs/<requestId>/` (gitignored)
- exits 1 if the result is `failed`

Leave out `--impl scrapers` to see the stub's output.

To run the whole flow, set `INGESTION_IMPL=scrapers` in `.env` and start the stack (`COMPOSE_PROFILES=app yarn stack:up`). Then press the button in the admin.

## Dependencies

Add them with uv, from `services/analyzer`:

```bash
uv add httpx
```

This updates `pyproject.toml` and `uv.lock`. Commit both. The Docker image installs from the lockfile.

If a scraper needs a system package, such as a headless browser, add it to `services/analyzer/Dockerfile`. Say so in your PR: it grows the image for every analyzer process.

## Secrets

API keys and cookies go in the environment, never in code:

1. Add a placeholder to `.env.example` under `# --- Ingestion scrapers ---`, e.g. `YOUTUBE_API_KEY=`.
2. Put the real value in your own `.env` (gitignored). For the shared environment, hand it over privately.
3. Read it with `os.environ["YOUTUBE_API_KEY"]`, or a pydantic-settings class.

Compose passes the whole `.env` to the `ingestion` service.

## LLMs

If you need an LLM to turn scraped data into personas, **don't add a vendor SDK here**. Every LLM call in OmniRecord goes through the provider interface in `services/swarm-worker/src/llm`, so the model and backend stay configuration. Talk to us first. The likely shape is a separate synthesis step in the swarm worker that reads your raw data from S3.

## Tests

Put them in `services/analyzer/tests/`, next to `test_ingestion.py`. Use saved sample responses, not live requests: CI has no network credentials.

Run everything with:

```bash
uv run ruff check . && uv run ruff format --check . && uv run pytest
```
