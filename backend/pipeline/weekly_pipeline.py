"""
backend/pipeline/weekly_pipeline.py
=====================================
SentiPulse — Prefect Weekly Orchestration Pipeline
====================================================

Scheduled every Monday at 00:00 UTC via a Prefect Cron deployment.

Pipeline Execution Order:
  1. scrape_reddit_task       → Fetch posts from configured subreddits
  2. preprocess_task          → Clean text (Pandas / Regex / NLTK)
  3. inference_task           → ANN sentiment prediction (Keras)
  4. upsert_logs_task         → Write predictions to Supabase sentiment_logs
  5. summarize_task           → Gemini structured executive summary
  6. upsert_summary_task      → Write summary to Supabase weekly_summaries

Each unit of work is a Prefect @task with retry logic.
The top-level @flow wires them together and handles graceful failure.

DEPLOY THIS PIPELINE:
─────────────────────
  # 1. Authenticate with Prefect Cloud (or start a local server)
  prefect cloud login          # for Prefect Cloud
  # -- OR --
  prefect server start         # for local Prefect server

  # 2. Deploy with the built-in cron schedule
  prefect deploy backend/pipeline/weekly_pipeline.py:sentipulse_weekly_flow \\
      --name "SentiPulse Weekly" \\
      --cron "0 0 * * 1" \\
      --timezone "UTC" \\
      --pool "default-agent-pool"

  # 3. Trigger a manual run to verify
  prefect deployment run "SentiPulse Weekly Pipeline/SentiPulse Weekly"

  # 4. Watch logs
  prefect flow-run logs --follow

RUN LOCALLY (without deployment):
  python backend/pipeline/weekly_pipeline.py
"""
from __future__ import annotations

import logging
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

# ── Project path bootstrap ────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

# ── Prefect ───────────────────────────────────────────────────────────────────
from prefect import flow, task, get_run_logger  # noqa: E402
from prefect.tasks import task_input_hash  # noqa: E402

# ── SentiPulse modules ────────────────────────────────────────────────────────
from backend.core.config import (  # noqa: E402
    REDDIT_POST_LIMIT,
    REDDIT_SUBREDDITS,
    SUPABASE_SERVICE_ROLE_KEY,
    SUPABASE_URL,
)
from backend.core.schemas import (  # noqa: E402
    PredictionResult,
    SentimentSummary,
)
from backend.core.analyzer import GeminiAnalyzer, InferenceEngine  # noqa: E402

# ── Supabase client ───────────────────────────────────────────────────────────
from supabase import create_client, Client as SupabaseClient  # noqa: E402

# ── Scraper & preprocessing helpers (reused from train_ann.py logic) ──────────
# Import the functions directly from the scripts package — avoids duplication
import importlib.util  # noqa: E402

def _load_train_module():
    """Dynamically load scripts/train_ann.py to reuse scraper/preprocessor."""
    spec = importlib.util.spec_from_file_location(
        "train_ann", ROOT / "scripts" / "train_ann.py"
    )
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


log = logging.getLogger("sentipulse.pipeline")


# =============================================================================
# Singleton holders — instantiated once per flow run, shared across tasks
# =============================================================================

_supabase: SupabaseClient | None = None
_engine: InferenceEngine | None = None
_gemini: GeminiAnalyzer | None = None


def _get_supabase() -> SupabaseClient:
    global _supabase
    if _supabase is None:
        _supabase = create_client(SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY)
    return _supabase


def _get_engine() -> InferenceEngine:
    global _engine
    if _engine is None:
        _engine = InferenceEngine()
    return _engine


def _get_gemini() -> GeminiAnalyzer:
    global _gemini
    if _gemini is None:
        _gemini = GeminiAnalyzer()
    return _gemini


# =============================================================================
# TASK 1 — Scrape Reddit
# =============================================================================

@task(
    name="scrape-reddit",
    description="Fetch posts from configured subreddits via Reddit public JSON API.",
    retries=3,
    retry_delay_seconds=30,
    tags=["scraper", "ingestion"],
)
def scrape_reddit_task(subreddits: list[str], limit: int) -> list[dict]:
    """
    Returns a list of raw record dicts:
      {source_id, raw_text, source_channel}

    Retries 3× with 30s delay to handle transient Reddit rate-limits.
    """
    logger = get_run_logger()
    train = _load_train_module()

    all_records: list[dict] = []
    for sub in subreddits:
        records = train._fetch_subreddit_posts(sub, limit)
        all_records.extend(records)

    # Deduplicate by source_id
    seen: set[str] = set()
    unique: list[dict] = []
    for r in all_records:
        if r["source_id"] not in seen:
            seen.add(r["source_id"])
            unique.append(r)

    logger.info(
        "Scraped %d unique records from %d subreddits.", len(unique), len(subreddits)
    )
    return unique


# =============================================================================
# TASK 2 — Preprocess Text
# =============================================================================

@task(
    name="preprocess-text",
    description="Clean raw Reddit text using Regex + NLTK stopword removal.",
    tags=["nlp", "preprocessing"],
)
def preprocess_task(records: list[dict]) -> list[dict]:
    """
    Adds a `cleaned_text` key to each record dict.
    Records that clean to empty strings are dropped (they would be
    labelled Neutral/0.0 by inference anyway, adding noise to summaries).
    """
    logger = get_run_logger()
    train = _load_train_module()

    cleaned_records: list[dict] = []
    for r in records:
        cleaned = train.clean_text(r["raw_text"])
        if cleaned.strip():
            r["cleaned_text"] = cleaned
            cleaned_records.append(r)

    dropped = len(records) - len(cleaned_records)
    logger.info(
        "Preprocessing complete: %d records kept, %d dropped (empty after clean).",
        len(cleaned_records),
        dropped,
    )
    return cleaned_records


# =============================================================================
# TASK 3 — ANN Inference
# =============================================================================

@task(
    name="run-ann-inference",
    description="Predict sentiment labels with the pre-trained Keras ANN.",
    tags=["inference", "ann"],
)
def inference_task(records: list[dict]) -> list[PredictionResult]:
    """
    Runs batch ANN inference on cleaned text.
    Returns one PredictionResult per record, in the same order.
    """
    logger = get_run_logger()
    engine = _get_engine()

    raw_texts = [r["raw_text"] for r in records]
    predictions = engine.predict(raw_texts)

    dist = {"Positive": 0, "Negative": 0, "Neutral": 0}
    for p in predictions:
        dist[p.sentiment_label] += 1

    logger.info("ANN inference complete. Distribution: %s", dist)
    return predictions


# =============================================================================
# TASK 4 — Upsert Sentiment Logs to Supabase
# =============================================================================

@task(
    name="upsert-sentiment-logs",
    description="Upsert ANN predictions into Supabase sentiment_logs table.",
    retries=2,
    retry_delay_seconds=10,
    tags=["database", "supabase"],
)
def upsert_logs_task(
    records: list[dict], predictions: list[PredictionResult]
) -> None:
    """
    Upserts one row per record into sentiment_logs.
    Uses Supabase's upsert with on_conflict='source_id' so re-running the
    Monday pipeline on the same posts is idempotent — no duplicate rows.
    """
    logger = get_run_logger()
    db = _get_supabase()

    rows: list[dict[str, Any]] = []
    for rec, pred in zip(records, predictions):
        rows.append(
            {
                "source_id": rec["source_id"],
                "source": "reddit",
                "source_channel": rec.get("source_channel", "unknown"),
                "raw_text": pred.raw_text,
                "cleaned_text": pred.cleaned_text,
                "sentiment_label": pred.sentiment_label,
                "confidence": round(pred.confidence, 4),
                # source_created_at not available from Reddit .json hot feed;
                # leave null — only original post timestamps would have it.
            }
        )

    # Upsert in batches of 500 to avoid Supabase payload size limits
    batch_size = 500
    total_upserted = 0
    for i in range(0, len(rows), batch_size):
        batch = rows[i : i + batch_size]
        db.table("sentiment_logs").upsert(
            batch, on_conflict="source_id"
        ).execute()
        total_upserted += len(batch)

    logger.info("Upserted %d rows into sentiment_logs.", total_upserted)


# =============================================================================
# TASK 5 — Gemini Executive Summary
# =============================================================================

@task(
    name="generate-gemini-summary",
    description="Call Gemini API to produce a structured English executive summary.",
    retries=2,
    retry_delay_seconds=15,
    tags=["genai", "gemini"],
)
def summarize_task(predictions: list[PredictionResult]) -> SentimentSummary:
    """
    Groups predictions by sentiment label and asks Gemini to produce
    a SentimentSummary with the exact structured schema.
    """
    logger = get_run_logger()
    gemini = _get_gemini()
    summary = gemini.summarize(predictions)
    logger.info("Gemini summary received. Positive recap: %s", summary.what_is_good[:80])
    return summary


# =============================================================================
# TASK 6 — Upsert Weekly Summary to Supabase
# =============================================================================

@task(
    name="upsert-weekly-summary",
    description="Write the Gemini executive summary into Supabase weekly_summaries.",
    retries=2,
    retry_delay_seconds=10,
    tags=["database", "supabase"],
)
def upsert_summary_task(
    predictions: list[PredictionResult],
    summary: SentimentSummary,
    source_channel: str,
) -> None:
    """
    Upserts a single row into weekly_summaries for today's Monday date.
    Uses on_conflict=(week_start, source_channel) so the row is replaced
    if the pipeline is re-run on the same Monday (safe idempotency).
    """
    logger = get_run_logger()
    db = _get_supabase()

    # This task always runs on Monday so today IS the week_start
    week_start: str = date.today().isoformat()

    dist = {"Positive": 0, "Negative": 0, "Neutral": 0}
    for p in predictions:
        dist[p.sentiment_label] += 1

    row: dict[str, Any] = {
        "week_start": week_start,
        "source_channel": source_channel,
        "total_analyzed": len(predictions),
        "positive_count": dist["Positive"],
        "negative_count": dist["Negative"],
        "neutral_count": dist["Neutral"],
        # Pydantic model → plain dict for JSONB storage
        "gemini_summary": summary.model_dump(),
    }

    db.table("weekly_summaries").upsert(
        row, on_conflict="week_start,source_channel"
    ).execute()

    logger.info(
        "Upserted weekly summary for %s / %s (total=%d, +%d -%d ~%d).",
        week_start,
        source_channel,
        len(predictions),
        dist["Positive"],
        dist["Negative"],
        dist["Neutral"],
    )


# =============================================================================
# MAIN FLOW
# =============================================================================

@flow(
    name="SentiPulse Weekly Pipeline",
    description=(
        "End-to-end weekly SentiPulse pipeline: scrape Reddit → "
        "preprocess → ANN inference → Supabase upsert → Gemini summary → "
        "Supabase upsert. Scheduled every Monday 00:00 UTC."
    ),
    log_prints=True,
)
def sentipulse_weekly_flow(
    subreddits: list[str] | None = None,
    limit_per_sub: int | None = None,
    source_channel_label: str = "combined",
) -> dict[str, Any]:
    """
    Top-level Prefect flow.

    Args:
        subreddits: Override the subreddits list from .env (useful for
                    manual one-off runs targeting a specific sub).
        limit_per_sub: Override REDDIT_POST_LIMIT from .env.
        source_channel_label: Label stored in weekly_summaries.source_channel.
                               Use "combined" for multi-subreddit runs or
                               the subreddit name for single-sub runs.

    Returns:
        A summary dict with run metadata (useful for Prefect UI display).
    """
    logger = get_run_logger()
    run_start = datetime.now(timezone.utc).isoformat()
    logger.info("══ SentiPulse Weekly Pipeline starting at %s ══", run_start)

    _subreddits = subreddits or REDDIT_SUBREDDITS
    _limit = limit_per_sub or REDDIT_POST_LIMIT

    # ── Step 1: Scrape ────────────────────────────────────────────────────────
    raw_records = scrape_reddit_task(_subreddits, _limit)

    if not raw_records:
        logger.warning("No records scraped — aborting pipeline.")
        return {"status": "aborted", "reason": "no_records_scraped"}

    # ── Step 2: Preprocess ────────────────────────────────────────────────────
    clean_records = preprocess_task(raw_records)

    if not clean_records:
        logger.warning("All records cleaned to empty — aborting pipeline.")
        return {"status": "aborted", "reason": "all_records_empty_after_clean"}

    # ── Step 3: ANN Inference ─────────────────────────────────────────────────
    predictions = inference_task(clean_records)

    # ── Step 4: Upsert logs ───────────────────────────────────────────────────
    upsert_logs_task(clean_records, predictions)

    # ── Step 5: Gemini summary ────────────────────────────────────────────────
    summary = summarize_task(predictions)

    # ── Step 6: Upsert summary ────────────────────────────────────────────────
    upsert_summary_task(predictions, summary, source_channel_label)

    dist = {"Positive": 0, "Negative": 0, "Neutral": 0}
    for p in predictions:
        dist[p.sentiment_label] += 1

    result = {
        "status": "success",
        "run_start_utc": run_start,
        "week_start": date.today().isoformat(),
        "source_channel": source_channel_label,
        "subreddits": _subreddits,
        "total_scraped": len(raw_records),
        "total_analyzed": len(predictions),
        "distribution": dist,
        "what_is_good": summary.what_is_good,
    }

    logger.info("══ Pipeline complete. Result: %s ══", result)
    return result


# =============================================================================
# Local runner — `python backend/pipeline/weekly_pipeline.py`
# =============================================================================

if __name__ == "__main__":
    import json
    result = sentipulse_weekly_flow()
    print("\n── Pipeline Result ────────────────────────────────────────")
    print(json.dumps(result, indent=2))
