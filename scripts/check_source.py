"""CLI sanity-check script for pluggable data sources."""
from __future__ import annotations

import argparse
import logging
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

# Ensure repo root is on sys.path when executed as `python scripts/check_source.py`
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from backend.core import config  # noqa: E402
from backend.pipeline.sources.registry import get_source  # noqa: E402


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(
        description="Fetch sample records from a configured SentiPulse data source."
    )
    parser.add_argument(
        "--source",
        default=config.SOURCE_NAME,
        help=f"Data source name (default: {config.SOURCE_NAME})",
    )
    parser.add_argument(
        "--since-days",
        type=int,
        default=config.SOURCE_LOOKBACK_DAYS,
        help=f"Lookback window in days (default: {config.SOURCE_LOOKBACK_DAYS})",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=config.SOURCE_LIMIT,
        help=f"Maximum records to fetch (default: {config.SOURCE_LIMIT})",
    )
    args = parser.parse_args()

    since = datetime.now(timezone.utc) - timedelta(days=args.since_days)
    source = get_source(args.source)
    records = source.fetch(since=since, limit=args.limit)

    print(
        f"\nFetched {len(records)} records from '{args.source}' "
        f"(since {since.isoformat()}, limit={args.limit})."
    )

    if not records:
        print("Zero records returned.")
        return 1

    print("\nSample records (up to 10):")
    for idx, rec in enumerate(records[:10], start=1):
        snippet = rec.raw_text[:80]
        print(
            f"  {idx:2d}. {rec.source_id} | {rec.source_channel} | "
            f"{rec.source_created_at.isoformat()} | {rec.reference_label} | {snippet!r}"
        )

    label_counts = Counter(rec.reference_label for rec in records)
    app_counts = Counter(rec.source_channel for rec in records)

    print("\nCounts per reference_label:")
    for label, count in sorted(label_counts.items(), key=lambda kv: str(kv[0])):
        print(f"  {label}: {count}")

    print("\nCounts per app:")
    for app, count in sorted(app_counts.items()):
        print(f"  {app}: {count}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
