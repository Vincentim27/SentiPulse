"""Source registry for pluggable data sources."""
from __future__ import annotations

from backend.pipeline.sources.base import Source
from backend.pipeline.sources.steam import SteamReviewsSource

_SOURCES: dict[str, type[SteamReviewsSource]] = {
    "steam": SteamReviewsSource,
}


def get_source(name: str) -> Source:
    """Instantiate and return a configured Source by name."""
    key = name.strip().lower()
    if key not in _SOURCES:
        valid = ", ".join(sorted(_SOURCES))
        raise ValueError(f"Unknown source {name!r}. Valid sources: {valid}")
    return _SOURCES[key]()
