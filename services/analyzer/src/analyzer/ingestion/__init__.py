"""Persona ingestion for the `ingestion.request` job (docs/contracts/ingestion.md, ADR-0008).

INGESTION_IMPL picks the builder: `scrapers` reads the artist's YouTube comments
(`scrapers/pipeline.py: build_personas`), `stub` (the default) returns stand-in personas.
"""

from analyzer.ingestion.errors import IngestionError
from analyzer.ingestion.host import ingest
from analyzer.ingestion.links import ArtistLinks
from analyzer.ingestion.models import (
    FanbaseFacts,
    IngestionFailed,
    IngestionReady,
    IngestionRequest,
    PersonaCard,
    PersonaSet,
)
from analyzer.ingestion.raw import RawStore

__all__ = [
    "ArtistLinks",
    "FanbaseFacts",
    "IngestionError",
    "IngestionFailed",
    "IngestionReady",
    "IngestionRequest",
    "PersonaCard",
    "PersonaSet",
    "RawStore",
    "ingest",
]
