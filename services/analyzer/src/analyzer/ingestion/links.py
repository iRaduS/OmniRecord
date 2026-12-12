"""Turn what an organizer typed into a profile URL. Pure."""

import re
from dataclasses import dataclass
from typing import Literal
from urllib.parse import quote

Platform = Literal["youtube", "instagram", "tiktok", "spotify"]


@dataclass(frozen=True)
class ArtistLinks:
    """Profile URLs to scrape. None where the organizer gave nothing for that platform."""

    youtube: str | None = None
    instagram: str | None = None
    tiktok: str | None = None
    spotify: str | None = None


_YOUTUBE_CHANNEL_ID = re.compile(r"^UC[\w-]{22}$")
_SPOTIFY_URI = re.compile(r"^spotify:artist:(\w+)$")


def profile_url(platform: Platform, value: str | None) -> str | None:
    """`@artist`, `artist` or a full URL → the platform's profile URL.

    >>> profile_url("tiktok", "@artist")
    'https://www.tiktok.com/@artist'
    """
    if value is None or not value.strip():
        return None
    value = value.strip()
    if re.match(r"^https?://", value, re.IGNORECASE):
        return value
    if value.lower().startswith(("www.", "youtube.com", "instagram.com", "tiktok.com", "open.")):
        return f"https://{value}"
    handle = quote(value.lstrip("@"), safe="._-")
    if platform == "youtube":
        if _YOUTUBE_CHANNEL_ID.match(value):
            return f"https://www.youtube.com/channel/{value}"
        return f"https://www.youtube.com/@{handle}"
    if platform == "instagram":
        return f"https://www.instagram.com/{handle}/"
    if platform == "tiktok":
        return f"https://www.tiktok.com/@{handle}"
    uri = _SPOTIFY_URI.match(value)
    return f"https://open.spotify.com/artist/{uri.group(1) if uri else handle}"
