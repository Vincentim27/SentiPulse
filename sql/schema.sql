-- =============================================================================
-- SentiPulse — Supabase PostgreSQL DDL
-- Run these statements once in the Supabase SQL Editor
-- (Dashboard → SQL Editor → New Query → Paste → Run)
-- =============================================================================

-- ---------------------------------------------------------------------------
-- 1. sentiment_logs
--    Stores every scraped/analyzed text unit with its ANN-predicted label
--    and optional Gemini one-sentence analysis.  Deduplicated on source_id.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS public.sentiment_logs (
    id              BIGSERIAL PRIMARY KEY,

    -- Unique identifier from the source platform (Reddit post/comment fullname)
    source_id       TEXT        NOT NULL,

    -- Source platform label (e.g. 'reddit', 'youtube', 'playground')
    source          TEXT        NOT NULL DEFAULT 'reddit',

    -- Subreddit or channel name the content was scraped from
    source_channel  TEXT,

    -- Raw text exactly as scraped (UTF-8, no length cap — Supabase uses TEXT)
    raw_text        TEXT        NOT NULL,

    -- Cleaned / preprocessed text fed into the TF-IDF vectorizer
    cleaned_text    TEXT,

    -- ANN predicted label: 'Positive' | 'Negative' | 'Neutral'
    sentiment_label TEXT        NOT NULL,

    -- ANN softmax confidence score for the predicted class (0.0 – 1.0)
    confidence      NUMERIC(5,4),

    -- Optional ground-truth label from the source (e.g. Steam thumbs up/down)
    reference_label TEXT,

    -- Unsupervised complaint-theme cluster ID (NULL for non-negative or unassigned)
    cluster_id      INT,

    -- Business week Monday date (YYYY-MM-DD, Asia/Jakarta)
    week_start      DATE,

    -- ISO-8601 UTC timestamp of the original post/comment
    source_created_at TIMESTAMPTZ,

    -- UTC timestamp when this row was inserted / last upserted
    inserted_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    -- Label validity checks
    CONSTRAINT chk_sentiment_logs_sentiment_label
        CHECK (sentiment_label IN ('Positive', 'Negative', 'Neutral')),

    CONSTRAINT chk_sentiment_logs_reference_label
        CHECK (reference_label IN ('Positive', 'Negative') OR reference_label IS NULL),

    -- Soft constraint: each source document is stored only once
    CONSTRAINT uq_sentiment_logs_source_id UNIQUE (source_id)
);

-- Index for fast dashboard queries by recency, sentiment, and week
CREATE INDEX IF NOT EXISTS idx_sentiment_logs_inserted_at
    ON public.sentiment_logs (inserted_at DESC);

CREATE INDEX IF NOT EXISTS idx_sentiment_logs_label
    ON public.sentiment_logs (sentiment_label);

CREATE INDEX IF NOT EXISTS idx_sentiment_logs_week_start
    ON public.sentiment_logs (week_start);

-- ---------------------------------------------------------------------------
-- 2. weekly_summaries
--    One row per Monday batch run. Stores the Gemini structured executive
--    summary (JSONB) alongside aggregate sentiment counts for the week.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS public.weekly_summaries (
    id              BIGSERIAL PRIMARY KEY,

    -- The Monday date this summary covers (YYYY-MM-DD, UTC)
    week_start      DATE        NOT NULL,

    -- Source platform label (e.g. 'steam', 'reddit')
    source          TEXT        NOT NULL DEFAULT 'steam',

    -- Source / subreddit label (allows multiple summaries per week if multi-sub)
    source_channel  TEXT        NOT NULL DEFAULT 'combined',

    -- Total texts analyzed in this run
    total_analyzed  INT         NOT NULL DEFAULT 0,

    -- Raw counts per sentiment class
    positive_count  INT         NOT NULL DEFAULT 0,
    negative_count  INT         NOT NULL DEFAULT 0,
    neutral_count   INT         NOT NULL DEFAULT 0,

    -- Gemini structured summary stored as JSONB.
    -- Schema mirrors the SentimentSummary Pydantic model:
    -- {
    --   "what_is_good": "<1-sentence positive recap>",
    --   "negative_critique": {
    --     "specific_issue": "...",
    --     "context":        "...",
    --     "next_steps":     "...",
    --     "priority":       "..."
    --   }
    -- }
    gemini_summary  JSONB,

    -- Clustered complaint themes extracted from negative feedback
    topics          JSONB,

    -- UTC timestamp when the Prefect flow wrote this row
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    -- Only one summary per channel per Monday run
    CONSTRAINT uq_weekly_summaries_week_channel UNIQUE (week_start, source_channel)
);

-- Index so the dashboard can quickly fetch the latest summary
CREATE INDEX IF NOT EXISTS idx_weekly_summaries_week_start
    ON public.weekly_summaries (week_start DESC);

-- ---------------------------------------------------------------------------
-- 3. Row-Level Security (RLS)
--    Enable RLS on both tables. The FastAPI backend connects with the
--    service-role key (bypasses RLS) while the React frontend never queries
--    Supabase directly — it only calls the FastAPI endpoints.
-- ---------------------------------------------------------------------------
ALTER TABLE public.sentiment_logs    ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.weekly_summaries  ENABLE ROW LEVEL SECURITY;

-- Allow the authenticated service-role to do everything (Supabase default)
-- No additional policies are needed for a backend-only Supabase setup.
-- If you later add a Supabase JS client, add SELECT policies here.
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE public.sentiment_logs TO service_role;
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE public.weekly_summaries TO service_role;
GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO service_role;

-- ---------------------------------------------------------------------------
-- 4. Verification helper — run after setup to confirm tables exist
-- ---------------------------------------------------------------------------
-- SELECT table_name FROM information_schema.tables
-- WHERE table_schema = 'public'
--   AND table_name IN ('sentiment_logs', 'weekly_summaries');
