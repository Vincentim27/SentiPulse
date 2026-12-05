"""
backend/api/routes/dashboard.py
================================
GET /dashboard/latest
  Returns the most recent weekly_summaries row with sentiment counts
  and the full Gemini structured summary, ready for the React dashboard.
"""
from __future__ import annotations

import sys
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from backend.core.config import SUPABASE_SERVICE_ROLE_KEY, SUPABASE_URL  # noqa: E402
from backend.core.schemas import DashboardResponse, SentimentSummary  # noqa: E402
from supabase import create_client  # noqa: E402

router = APIRouter()

# Module-level Supabase client (read-only queries; no lifespan needed)
_db = create_client(SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY)


@router.get(
    "/latest",
    response_model=DashboardResponse,
    summary="Fetch the latest Monday executive summary",
    description=(
        "Returns the most recently stored weekly_summaries row including "
        "sentiment distribution counts and the Gemini structured executive summary."
    ),
)
async def get_latest_dashboard() -> DashboardResponse:
    """
    Queries weekly_summaries ordered by week_start DESC, limit 1.
    Returns 404 if no summary has been generated yet (pipeline hasn't run).
    """
    response = (
        _db.table("weekly_summaries")
        .select("*")
        .order("week_start", desc=True)
        .limit(1)
        .execute()
    )

    rows = response.data
    if not rows:
        raise HTTPException(
            status_code=404,
            detail=(
                "No weekly summary found. "
                "Run the pipeline first: python scripts/run_pipeline_now.py"
            ),
        )

    row = rows[0]

    # Parse the JSONB gemini_summary back into a Pydantic model
    gemini_summary: SentimentSummary | None = None
    raw_summary = row.get("gemini_summary")
    if raw_summary:
        try:
            gemini_summary = SentimentSummary.model_validate(raw_summary)
        except Exception:
            # If the stored JSON is malformed, return the rest of the data
            # without crashing — the frontend handles a null summary gracefully.
            gemini_summary = None

    return DashboardResponse(
        week_start=str(row["week_start"]),
        source_channel=row.get("source_channel", "combined"),
        total_analyzed=row.get("total_analyzed", 0),
        positive_count=row.get("positive_count", 0),
        negative_count=row.get("negative_count", 0),
        neutral_count=row.get("neutral_count", 0),
        gemini_summary=gemini_summary,
    )
