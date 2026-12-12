# ADR-0010: TikTok through a scraping service, for the demo only

- Status: proposed (2026-12-12). Off by default (`TIKTOK_SOURCE=off`).
- Changes: "Collect only what the platforms' terms allow" in [contracts/ingestion.md](../contracts/ingestion.md) §5, for TikTok and for the demo.

## Context

The same artist can have a very different audience on TikTok than on YouTube: in a test with Bad Bunny, loyal fans were 47% on TikTok (278 people) and 14% on YouTube (300 people). That is worth showing in the demo.

TikTok has an official way to read the comments on an account's own videos, but the artist has to connect the account, and TikTok has to approve our app first. Neither fits in a hackathon.

## Decision

- **For the demo,** public TikTok comments are read with a scraping service (Apify). TikTok's terms don't allow this, so it is off by default, small (300 comments per press) and never used for customers.
- **In the product,** the artist connects their own account, and a collector for TikTok's official API replaces this one. The rest of the pipeline doesn't change: both give the same `Account`, `Post` and `RawComment`.
- **We say so.** The Personas tab names the platforms that were read this way.
- **Nothing is left behind.** Usernames and pictures are never requested, and the run's data is deleted from Apify as soon as we have it.
- **The cost is capped** per run (`APIFY_MAX_USD_PER_RUN`), and a paid run is never started twice by a retry.

## Consequences

- Platforms count the same in the result, however many comments each has. A platform with fewer than 100 fans who said why they are here counts for less.
- The same person on two platforms counts as two people. Connecting them would mean identifying them.
- Only the artist's own videos are read on TikTok, not fans' concert videos.
- A scraper can break at any time. If TikTok fails, the job tries once more and then goes on with YouTube.

Remove `collectors/apify.py` and `collectors/tiktok.py` when the official connection lands.
