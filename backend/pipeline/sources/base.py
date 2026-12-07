"""Base data structures and protocol for pluggable data sources."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Protocol


@dataclass(slots=True)
class RawRecord:
    """Normalized raw feedback item returned by any Source implementation."""

    source_id: str
    source: str
    source_channel: str
    raw_text: str
    source_created_at: datetime
    reference_label: str | None
    meta: dict[str, Any] = field(default_factory=dict)


class Source(Protocol):
    """Protocol that every pluggable feedback source must implement."""

    def fetch(self, since: datetime, limit: int) -> list[RawRecord]:
        """Fetch up to `limit` records created on or after `since` (UTC)."""
        ...
