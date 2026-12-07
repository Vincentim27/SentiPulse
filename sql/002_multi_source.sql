-- =============================================================================
-- SentiPulse — Migration 002: Multi-source & theme clustering support
-- Idempotent migration (safe to run multiple times in Supabase SQL Editor).
-- =============================================================================

-- ---------------------------------------------------------------------------
-- 1. sentiment_logs: new columns
-- ---------------------------------------------------------------------------
ALTER TABLE public.sentiment_logs
    ADD COLUMN IF NOT EXISTS week_start      DATE,
    ADD COLUMN IF NOT EXISTS reference_label TEXT,
    ADD COLUMN IF NOT EXISTS cluster_id      INT;

-- ---------------------------------------------------------------------------
-- 2. sentiment_logs: CHECK constraints (guarded by pg_constraint checks)
-- ---------------------------------------------------------------------------
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1
        FROM pg_constraint
        WHERE conname = 'chk_sentiment_logs_sentiment_label'
          AND conrelid = 'public.sentiment_logs'::regclass
    ) THEN
        ALTER TABLE public.sentiment_logs
            ADD CONSTRAINT chk_sentiment_logs_sentiment_label
            CHECK (sentiment_label IN ('Positive', 'Negative', 'Neutral'));
    END IF;
END
$$;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1
        FROM pg_constraint
        WHERE conname = 'chk_sentiment_logs_reference_label'
          AND conrelid = 'public.sentiment_logs'::regclass
    ) THEN
        ALTER TABLE public.sentiment_logs
            ADD CONSTRAINT chk_sentiment_logs_reference_label
            CHECK (reference_label IN ('Positive', 'Negative') OR reference_label IS NULL);
    END IF;
END
$$;

-- ---------------------------------------------------------------------------
-- 3. sentiment_logs: index on week_start
-- ---------------------------------------------------------------------------
CREATE INDEX IF NOT EXISTS idx_sentiment_logs_week_start
    ON public.sentiment_logs (week_start);

-- ---------------------------------------------------------------------------
-- 4. weekly_summaries: new columns
-- ---------------------------------------------------------------------------
ALTER TABLE public.weekly_summaries
    ADD COLUMN IF NOT EXISTS topics JSONB,
    ADD COLUMN IF NOT EXISTS source TEXT NOT NULL DEFAULT 'steam';

-- ---------------------------------------------------------------------------
-- 5. Explicit privileges for service_role only (no anon/authenticated grants)
-- ---------------------------------------------------------------------------
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE public.sentiment_logs TO service_role;
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE public.weekly_summaries TO service_role;
GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO service_role;
