"""Says who an artist's audience is, from what they wrote. An AI reads, plain code counts."""

from analyzer.ingestion.scrapers.audience.run import profile
from analyzer.ingestion.scrapers.audience.schema import Evidence, Profile, Reviews

__all__ = ["Evidence", "Profile", "Reviews", "profile"]
