# ADR-0010: TikTok and Instagram through a scraping service, for the demo only

- Status: proposed (2026-12-12). Off by default (`TIKTOK_SOURCE=off`, `INSTAGRAM_SOURCE=off`).
- Changes: "Collect only what the platforms' terms allow" in [contracts/ingestion.md](../contracts/ingestion.md) §5, for TikTok and Instagram and for the demo.

## Context

The same artist can have a very different audience on each platform: in a test with Bad Bunny, loyal fans were 47% on TikTok (278 people) and 14% on YouTube (300 people). That is worth showing in the demo.

Both platforms have an official way to read the comments on an account's own posts, but the artist has to connect the account, and the platform has to approve our app before other people can use it. That doesn't fit in a hackathon.

## Decision

- **For the demo,** public TikTok and Instagram comments are read with a scraping service (Apify). The platforms' terms don't allow this, so it is off by default, small (300 and 225 comments per press) and never used for customers.
- **In the product,** the artist connects their own account, and collectors for the official APIs replace these. The rest of the pipeline doesn't change: both give the same `Account`, `Post` and `RawComment`.
- **We say so.** The Personas tab names the platforms that were read this way.
- **Nothing is left behind.** Usernames and pictures are never requested, and the run's data is deleted from Apify as soon as we have it.
- **The cost is capped** per run (`APIFY_MAX_USD_PER_RUN`), and a paid run is never started twice by a retry.

## Consequences

- Platforms count the same in the result, however many comments each has. A platform with fewer than 100 fans who said why they are here counts for less.
- The same person on two platforms counts as two people. Connecting them would mean identifying them.
- Only the artist's own posts are read there, not fans' concert videos. Instagram posts made together with another account are left out when that account published them.
- Apify's free plan gives 15 comments per Instagram post, so few are read from many posts.
- Instagram comments are often only emojis, so fewer people say why they are there.
- A scraper can break at any time. If a platform fails, the job tries once more and then goes on with the others.

Remove `collectors/apify.py`, `collectors/tiktok.py` and `collectors/instagram.py` when the official connections land.
