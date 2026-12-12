"""Collects what an artist's fans write on a platform, cleaned and grouped by person."""

from analyzer.ingestion.scrapers.collecting.collect import collect
from analyzer.ingestion.scrapers.collecting.schema import Collected, Platform

__all__ = ["Collected", "Platform", "collect"]
