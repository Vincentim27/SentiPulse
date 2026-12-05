"""
backend/api/main.py
====================
SentiPulse — FastAPI Application Entry Point
=============================================

Endpoints:
  GET  /                        Health check
  GET  /dashboard/latest        Latest Monday summary + sentiment counts
  POST /playground/analyze      Live stateless ANN + Gemini analysis

Run locally:
    uvicorn backend.api.main:app --reload --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.core.config import API_HOST, API_PORT, CORS_ORIGINS  # noqa: E402
from backend.core.analyzer import InferenceEngine, GeminiAnalyzer  # noqa: E402
from backend.api.routes import dashboard, playground  # noqa: E402

log = logging.getLogger("sentipulse.api")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)


# =============================================================================
# App State — singletons loaded once at startup
# =============================================================================

class AppState:
    engine: InferenceEngine
    gemini: GeminiAnalyzer


# =============================================================================
# Lifespan — load heavy artifacts before first request
# =============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Load ANN + Gemini clients once at startup; release on shutdown."""
    log.info("SentiPulse API starting — loading inference artifacts…")
    app.state.engine = InferenceEngine()
    app.state.gemini = GeminiAnalyzer()
    log.info("Artifacts loaded. API ready.")
    yield
    log.info("SentiPulse API shutting down.")


# =============================================================================
# FastAPI App
# =============================================================================

app = FastAPI(
    title="SentiPulse API",
    description=(
        "AI-powered Reddit sentiment analysis — weekly executive summaries "
        "and real-time live playground inference."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Route registration ────────────────────────────────────────────────────────
app.include_router(dashboard.router, prefix="/dashboard", tags=["Dashboard"])
app.include_router(playground.router, prefix="/playground", tags=["Playground"])


@app.get("/", tags=["Health"])
async def health_check() -> dict[str, str]:
    return {"status": "ok", "service": "SentiPulse API", "version": "1.0.0"}


# =============================================================================
# Local runner
# =============================================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "backend.api.main:app",
        host=API_HOST,
        port=API_PORT,
        reload=True,
    )
