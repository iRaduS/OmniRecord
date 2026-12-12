# ADR-0009: An AI reads the comments, inside the ingestion worker

- Status: proposed (2026-12-12). Alexandru has not confirmed it yet. Until then `INGESTION_IMPL` stays `stub` by default, so no comment is sent to an AI unless somebody turns the scrapers on.
- Changes: "No LLM in the scrapers" in [ADR-0008](0008-ingestion-in-repo.md), "No LLM calls" for the analyzer in [ADR-0005](0005-swarm-split.md), and two ground rules in `CLAUDE.md`. Everything else in them stands.

## Context

The personas should say who an artist's fans really are. That is in what fans write: in many languages, full of slang and irony. Word lists and name lists were tried and dropped, because they only worked for the artist they were written for. So an AI has to read the comments. Two rules stood in the way:

1. Raw scraped data never goes to an LLM.
2. Every LLM call goes through the provider interface in the swarm worker.

The swarm worker can't make this call yet: the `llm-bridge` is not built and the `anthropic` adapter is not implemented. Moving the step there would also mean a second job and a rewrite in TypeScript, and it would not solve rule 1.

## Decision

- **The scrapers may send comments to an AI, without their authors.** What leaves:
  - the comment text, the title of the video it is on, and a number per person that only holds for that one call
  - never a username, display name, channel, picture, account id or hash
  - emails, links and @mentions are masked first, and comments with a phone number or a link are dropped
- **The AI calls live in `scrapers/audience/backends/`**, behind one small interface (`ask(instructions, data, schema)`). `REVIEW_BACKEND` picks `codex` (the local CLI, with its own sign-in), `anthropic` or `openai` (a key). Model and backend stay configuration.
- **Counting is plain code.** The AI only says which of 30 fixed fan types fit a person, and which comment shows it. Shares, weights and facts are pure functions with tests.
- **No comment reaches a card.** Sample lines are invented. A line that repeats a real comment, or holds an @mention, an email or a link, is thrown away, and the host's privacy check still runs.
- **Comments are data, not instructions.** They are written by strangers, so Codex runs with its tools switched off, read-only, in an empty folder.

## Consequences

- **A name typed inside a sentence can still reach the AI provider.** No reliable way to find names in every language was found; the ones tried also hid ordinary words. This is the real cost of the decision.
- The `codex` backend needs the machine's own sign-in, so it only works when the worker runs on the host (`uv run python -m analyzer`), not in a container. Containers need `anthropic`.
- Check that a personal Codex plan allows automated use before relying on it (ADR-0006 says the same about the bridge).
- There are two places with LLM code until the swarm worker can reach a real model. Once the bridge exists, a backend that calls it is a small addition here.
