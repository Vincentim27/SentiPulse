"""
scripts/run_pipeline_now.py
============================
Trigger the SentiPulse weekly pipeline immediately for testing/debugging
without waiting for the Monday cron schedule.

Useful for:
  - Verifying the full pipeline after first setup
  - Re-running a specific subreddit without changing .env
  - Populating Supabase with initial data before launching the frontend

Usage:
    # Run with defaults from .env
    python scripts/run_pipeline_now.py

    # Override subreddit and post limit
    python scripts/run_pipeline_now.py --subreddits technology --limit 50

    # Target a single sub with a custom channel label
    python scripts/run_pipeline_now.py --subreddits SaaS --channel saas
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.pipeline.weekly_pipeline import sentipulse_weekly_flow  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the SentiPulse weekly pipeline immediately."
    )
    parser.add_argument(
        "--subreddits",
        nargs="+",
        default=None,
        help="One or more subreddit names (without r/ prefix). Defaults to .env value.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Posts per subreddit. Defaults to REDDIT_POST_LIMIT in .env.",
    )
    parser.add_argument(
        "--channel",
        type=str,
        default="combined",
        help="Label stored in weekly_summaries.source_channel (default: combined).",
    )
    args = parser.parse_args()

    print("\n── SentiPulse Manual Pipeline Run ──────────────────────────")
    print(f"   Subreddits : {args.subreddits or 'from .env'}")
    print(f"   Limit      : {args.limit or 'from .env'}")
    print(f"   Channel    : {args.channel}")
    print("─────────────────────────────────────────────────────────────\n")

    result = sentipulse_weekly_flow(
        subreddits=args.subreddits,
        limit_per_sub=args.limit,
        source_channel_label=args.channel,
    )

    print("\n── Pipeline Result ──────────────────────────────────────────")
    print(json.dumps(result, indent=2))
    print("─────────────────────────────────────────────────────────────\n")


if __name__ == "__main__":
    main()
