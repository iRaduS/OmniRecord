"""INGESTION_IMPL=stub: a deterministic stand-in for the scrapers.

Builds `personaCount` hand-written archetypes around the artist's name, city and platforms, with
weights derived from a hash of the artist's name. Same request, same personas. Collects nothing:
the fan-base facts say so, and the only raw object is the list of links it would have scraped.
"""

import hashlib
from datetime import UTC, datetime

from analyzer.ingestion.models import FanbaseFacts, IngestionRequest, PersonaCard, PersonaSet
from analyzer.ingestion.raw import RawStore

STUB_EVIDENCE = "Stand-in archetype from the ingestion stub; no fan data was collected."

# Ordered by how often the segment shows up for live-music artists, so small sets stay useful.
# {artist} and {city} are filled in from the request.
_ARCHETYPES: tuple[dict, ...] = (
    {
        "key": "superfan",
        "name": "Superfan",
        "tagline": "Knows every lyric and has been to every {artist} show in reach",
        "base": 0.24,
        "age_range": "18-34",
        "traits": {"openness": 7, "extraversion": 8, "agreeableness": 8, "neuroticism": 5},
        "values": ["loyalty", "being there", "community"],
        "humor": "inside jokes from the fandom",
        "attention_span_seconds": 20,
        "hooks_that_work": ["the artist close up", "crowd singing every word", "fan favorites"],
        "scroll_away_triggers": ["long shots with no artist", "bad audio"],
        "share_triggers": ["moments they were part of", "rare songs live"],
        "voice_samples": ["I was RIGHT there", "this is the version I needed"],
        "follows_artist_for": ["live shows", "behind the scenes"],
    },
    {
        "key": "casual-scroller",
        "name": "Casual Scroller",
        "tagline": "Knows the hits, decides in two seconds whether to keep watching",
        "base": 0.2,
        "age_range": "18-44",
        "traits": {"openness": 5, "conscientiousness": 4, "extraversion": 6},
        "values": ["fun", "low effort"],
        "humor": "memes, quick reactions",
        "attention_span_seconds": 3,
        "hooks_that_work": ["the chorus everyone knows", "a big visual in the first second"],
        "scroll_away_triggers": ["slow intros", "anything that feels like an ad"],
        "share_triggers": ["a moment that works without context"],
        "voice_samples": ["ok this goes hard", "wait who is this"],
    },
    {
        "key": "rave-kid",
        "name": "Rave Kid",
        "tagline": "Lives for the drop and the lights",
        "base": 0.14,
        "age_range": "18-26",
        "traits": {"openness": 8, "conscientiousness": 3, "extraversion": 9, "neuroticism": 5},
        "values": ["energy", "freedom"],
        "humor": "chaotic, emoji-heavy",
        "aesthetic": "strobes, lasers, sweaty crowds",
        "attention_span_seconds": 6,
        "hooks_that_work": ["the drop", "crowd jumping", "lights synced to the music"],
        "scroll_away_triggers": ["parts that drag", "static wide shots", "low energy"],
        "share_triggers": ["drops that hit", "tagging friends for the next show"],
        "voice_samples": ["THE DROP", "need to be in this crowd asap"],
    },
    {
        "key": "audio-purist",
        "name": "Audio Purist",
        "tagline": "Listens with headphones and notices every bad cut in the sound",
        "base": 0.1,
        "age_range": "25-44",
        "traits": {"openness": 7, "conscientiousness": 8, "extraversion": 3},
        "values": ["craft", "sound quality"],
        "humor": "dry",
        "attention_span_seconds": 25,
        "hooks_that_work": ["clean live vocals", "cuts on the beat"],
        "scroll_away_triggers": ["clipped or distorted audio", "cuts off the beat"],
        "share_triggers": ["a live version better than the record"],
        "voice_samples": ["the mix on this is actually clean", "those cuts land on the beat"],
    },
    {
        "key": "aesthetic-curator",
        "name": "Aesthetic Curator",
        "tagline": "Saves videos that look like a film still",
        "base": 0.08,
        "age_range": "20-32",
        "traits": {"openness": 9, "conscientiousness": 6, "extraversion": 5},
        "values": ["beauty", "taste"],
        "aesthetic": "golden light, silhouettes, film grain",
        "attention_span_seconds": 10,
        "hooks_that_work": ["striking first frame", "silhouettes against stage light"],
        "scroll_away_triggers": ["shaky phone footage", "cluttered frames"],
        "share_triggers": ["frames that work as a still"],
        "voice_samples": ["the colors in this", "every frame is a poster"],
    },
    {
        "key": "local-pride",
        "name": "Local Pride",
        "tagline": "Here because {artist} played {city}",
        "base": 0.07,
        "age_range": "18-54",
        "traits": {"extraversion": 7, "agreeableness": 8},
        "values": ["hometown", "belonging"],
        "attention_span_seconds": 12,
        "hooks_that_work": ["the city on screen", "the artist talking to the crowd"],
        "scroll_away_triggers": ["footage that could be from any city"],
        "share_triggers": ["seeing their city on the artist's channel"],
        "voice_samples": ["{city} showed up", "best crowd of the tour, no debate"],
    },
    {
        "key": "first-timer",
        "name": "First-Timer",
        "tagline": "Saw {artist} live for the first time and wants to relive it",
        "base": 0.05,
        "age_range": "16-30",
        "traits": {"openness": 8, "neuroticism": 6},
        "values": ["discovery", "memories"],
        "attention_span_seconds": 15,
        "hooks_that_work": ["the opening moment", "wide shots of the whole venue"],
        "scroll_away_triggers": ["deep cuts they don't know yet"],
        "share_triggers": ["proof they were there"],
        "voice_samples": ["my first show and it was this", "still not over it"],
    },
    {
        "key": "nostalgic-fan",
        "name": "Nostalgic Fan",
        "tagline": "Has followed {artist} since the early days",
        "base": 0.04,
        "age_range": "28-45",
        "traits": {"conscientiousness": 6, "agreeableness": 7, "openness": 5},
        "values": ["history", "authenticity"],
        "attention_span_seconds": 18,
        "hooks_that_work": ["old songs played live", "callbacks to earlier tours"],
        "scroll_away_triggers": ["trendy edits", "only the new single"],
        "share_triggers": ["old songs live"],
        "voice_samples": ["been here since the first record", "they still play it like 2015"],
    },
    {
        "key": "critic",
        "name": "Critic",
        "tagline": "Watches to the end and says what didn't work",
        "base": 0.03,
        "age_range": "25-50",
        "traits": {"openness": 7, "conscientiousness": 8, "agreeableness": 3},
        "values": ["honesty", "craft"],
        "humor": "sarcastic",
        "attention_span_seconds": 30,
        "hooks_that_work": ["a clear structure", "a strong ending"],
        "scroll_away_triggers": ["repetition", "random cuts", "filler"],
        "share_triggers": ["rarely shares; comments instead"],
        "voice_samples": ["solid, but the middle drags", "this edit finally gets the pacing"],
    },
    {
        "key": "dance-challenger",
        "name": "Dance Challenger",
        "tagline": "Turns every hook into a dance",
        "base": 0.02,
        "age_range": "15-24",
        "platforms": ["tiktok"],
        "traits": {"extraversion": 9, "openness": 7},
        "values": ["trends", "play"],
        "attention_span_seconds": 4,
        "hooks_that_work": ["a hook short enough to loop", "people dancing in the crowd"],
        "scroll_away_triggers": ["no clear beat", "long talking parts"],
        "share_triggers": ["a loop they can dance to"],
        "voice_samples": ["learning this tonight", "the loop at the end"],
    },
    {
        "key": "backstage-curious",
        "name": "Backstage Curious",
        "tagline": "Wants the moments between songs",
        "base": 0.02,
        "age_range": "18-40",
        "traits": {"openness": 8, "agreeableness": 7},
        "values": ["closeness", "authenticity"],
        "attention_span_seconds": 14,
        "hooks_that_work": ["candid moments", "the artist reacting to the crowd"],
        "scroll_away_triggers": ["over-polished edits"],
        "share_triggers": ["a candid moment"],
        "voice_samples": ["the way they laughed there", "more of this unscripted side"],
    },
    {
        "key": "sing-along",
        "name": "Sing-Along",
        "tagline": "Records the chorus to sing it again in the car",
        "base": 0.01,
        "age_range": "18-50",
        "traits": {"extraversion": 7, "agreeableness": 8},
        "values": ["joy", "togetherness"],
        "attention_span_seconds": 10,
        "hooks_that_work": ["the whole crowd singing", "lyrics everyone knows"],
        "scroll_away_triggers": ["instrumental stretches"],
        "share_triggers": ["a chorus loud enough to feel"],
        "voice_samples": ["the crowd took over the chorus", "singing this all week"],
    },
)


def _fill(value: object, **context: str) -> object:
    if isinstance(value, str):
        return value.format(**context)
    if isinstance(value, list):
        return [_fill(v, **context) for v in value]
    return value


def _jitter(artist: str, key: str) -> float:
    """A stable factor in [0.75, 1.25) from the artist and persona key."""
    digest = hashlib.sha256(f"{artist.strip().lower()}|{key}".encode()).digest()
    return 0.75 + int.from_bytes(digest[:4], "big") / 2**32 * 0.5


def build_personas(
    request: IngestionRequest, raw: RawStore, *, now: datetime | None = None
) -> PersonaSet:
    links = request.links
    platforms = [p for p in ("youtube", "instagram", "tiktok") if getattr(links, p)]
    artist = request.artist.name.strip() or "the artist"
    city = (request.event.city or "").strip() or "their city"
    raw.save_json(
        "stub/links.json",
        {"artist": artist, "links": {p: getattr(links, p) for p in platforms}, "collected": []},
    )

    chosen = _ARCHETYPES[: request.persona_count]
    weights = [a["base"] * _jitter(artist, a["key"]) for a in chosen]
    total = sum(weights)
    cards = []
    for archetype, weight in zip(chosen, weights, strict=True):
        fields = {k: v for k, v in archetype.items() if k != "base"}
        fields = {k: _fill(v, artist=artist, city=city) for k, v in fields.items()}
        fields.setdefault("platforms", platforms or None)
        fields.setdefault("locales", [request.language])
        fields.setdefault("follows_artist_for", ["live shows", "new music"])
        cards.append(
            PersonaCard(
                **fields,
                weight=round(weight / total, 4),
                evidence=[STUB_EVIDENCE],
            )
        )

    return PersonaSet(
        fanbase=FanbaseFacts(
            artist=artist,
            collected_at=now or datetime.now(UTC),
            notes=(
                "Stand-in data from the ingestion stub (INGESTION_IMPL=stub): nothing was "
                "scraped. Platforms on file: " + (", ".join(platforms) or "none") + "."
            ),
        ),
        personas=cards,
    )
