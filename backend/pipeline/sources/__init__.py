"""Pluggable data source implementations for SentiPulse."""
from __future__ import annotations

from backend.pipeline.sources.base import RawRecord, Source
from backend.pipeline.sources.registry import get_source
from backend.pipeline.sources.steam import SteamReviewsSource

__all__ = ["RawRecord", "Source", "SteamReviewsSource", "get_source"]
