"""
backend/core/config.py
Central configuration loader — reads .env once and exposes typed settings
so every module imports from here instead of calling os.getenv() inline.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Load .env from the repo root (two levels above this file: backend/core → root)
_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(_ROOT / ".env")


def _require(key: str) -> str:
    """Return env var value or raise a clear error at startup."""
    value = os.getenv(key)
    if not value:
        raise EnvironmentError(
            f"Required environment variable '{key}' is not set. "
            "Copy .env.example to .env and fill in the value."
        )
    return value


# ── Supabase ─────────────────────────────────────────────────────────────────
SUPABASE_URL: str = _require("SUPABASE_URL")
SUPABASE_SERVICE_ROLE_KEY: str = _require("SUPABASE_SERVICE_ROLE_KEY")

# ── Gemini ────────────────────────────────────────────────────────────────────
GEMINI_API_KEY: str = _require("GEMINI_API_KEY")
GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")

# ── Reddit Scraper ────────────────────────────────────────────────────────────
REDDIT_CLIENT_ID: str = os.getenv("REDDIT_CLIENT_ID", "")
REDDIT_CLIENT_SECRET: str = os.getenv("REDDIT_CLIENT_SECRET", "")
REDDIT_USER_AGENT: str = os.getenv(
    "REDDIT_USER_AGENT", "SentiPulse/1.0 by anonymous"
)
REDDIT_SUBREDDITS: list[str] = [
    s.strip()
    for s in os.getenv("REDDIT_SUBREDDITS", "technology,SaaS").split(",")
    if s.strip()
]
REDDIT_POST_LIMIT: int = int(os.getenv("REDDIT_POST_LIMIT", "100"))

# ── Model Artifacts ───────────────────────────────────────────────────────────
ANN_MODEL_PATH: Path = _ROOT / os.getenv(
    "ANN_MODEL_PATH", "models/sentiment_ann.keras"
)
TFIDF_VECTORIZER_PATH: Path = _ROOT / os.getenv(
    "TFIDF_VECTORIZER_PATH", "models/tfidf_vectorizer.pkl"
)
LABEL_ENCODER_PATH: Path = _ROOT / os.getenv(
    "LABEL_ENCODER_PATH", "models/label_encoder.pkl"
)

# ── FastAPI ───────────────────────────────────────────────────────────────────
API_HOST: str = os.getenv("API_HOST", "0.0.0.0")
API_PORT: int = int(os.getenv("API_PORT", "8000"))
CORS_ORIGINS: list[str] = [
    o.strip()
    for o in os.getenv(
        "CORS_ORIGINS", "http://localhost:5173,http://localhost:3000"
    ).split(",")
    if o.strip()
]
