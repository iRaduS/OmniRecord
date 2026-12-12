"""Collects what an artist's fans write on YouTube, cleaned and grouped by person."""

from analyzer.ingestion.scrapers.youtube.collect import collect
from analyzer.ingestion.scrapers.youtube.schema import Collected

__all__ = ["Collected", "collect"]
