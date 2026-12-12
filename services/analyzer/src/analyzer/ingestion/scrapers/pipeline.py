"""Entry point for the persona scrapers (INGESTION_IMPL=scrapers). See README.md in this folder.

Fill in `build_personas`. Everything around it (the queue, retries, S3, validation, the result
message, the admin button) is already in place.
"""

from analyzer.ingestion.models import IngestionRequest, PersonaSet
from analyzer.ingestion.raw import RawStore


def build_personas(request: IngestionRequest, raw: RawStore) -> PersonaSet:
    """Scrape the artist's YouTube, Instagram and TikTok and return the fan personas.

    Args:
        request: what the organizer asked for.
            request.artist.name                 "Artist Name"
            request.links.youtube               "https://www.youtube.com/@artist" or None
            request.links.instagram             "https://www.instagram.com/artist/" or None
            request.links.tiktok                "https://www.tiktok.com/@artist" or None
            request.persona_count               how many personas to return (1-12)
            request.language                    language for the persona text, e.g. "en"
            request.event.title / .city / .date context for the event
        raw: where to keep what you scraped, e.g. raw.save_json("youtube/comments.json", data).
            Saved under ingestion/<requestId>/raw/ in S3. Raw data never goes anywhere else.

    Returns:
        PersonaSet(fanbase=FanbaseFacts(...), personas=[PersonaCard(...), ...]).
        At most `request.persona_count` personas (the heaviest are kept); weights are renormalized.

    Raises:
        IngestionError(code, message, retryable=...) for failures the organizer should see.
        Any other exception is retried with backoff, then reported as `scraper_error`.
    """
    raise NotImplementedError("persona scrapers are not implemented yet")
