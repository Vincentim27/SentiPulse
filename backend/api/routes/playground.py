"""
backend/api/routes/playground.py
==================================
POST /playground/analyze
  Accepts 1–N raw comment strings, runs ANN inference + Gemini summary
  in real-time, and returns the full structured result WITHOUT saving
  anything to Supabase (stateless sandbox).
"""
from __future__ import annotations

import sys
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from backend.core.schemas import (  # noqa: E402
    PlaygroundRequest,
    PlaygroundResponse,
    PredictionResult,
)

router = APIRouter()

_MAX_TEXTS = 200   # Reasonable cap to prevent abuse / context-window overflow


@router.post(
    "/analyze",
    response_model=PlaygroundResponse,
    summary="Live stateless sentiment analysis sandbox",
    description=(
        "Accepts 1–200 raw text strings, runs ANN sentiment prediction and "
        "Gemini structured executive summary in real-time. "
        "Results are NOT saved to Supabase."
    ),
)
async def analyze_playground(
    body: PlaygroundRequest, request: Request
) -> PlaygroundResponse:
    """
    Uses the InferenceEngine and GeminiAnalyzer singletons loaded at startup
    (available via request.app.state) to avoid reloading heavy artifacts
    per request.
    """
    if len(body.texts) > _MAX_TEXTS:
        raise HTTPException(
            status_code=422,
            detail=f"Maximum {_MAX_TEXTS} texts per request. Received {len(body.texts)}.",
        )

    # Strip blank strings — give a clear error if everything is blank
    texts = [t.strip() for t in body.texts if t.strip()]
    if not texts:
        raise HTTPException(
            status_code=422,
            detail="All submitted texts are empty. Please provide at least one non-empty string.",
        )

    engine = request.app.state.engine
    gemini = request.app.state.gemini

    # ANN batch inference
    predictions: list[PredictionResult] = engine.predict(texts)

    # Gemini structured summary
    summary = gemini.summarize(predictions)

    # Build aggregate counts
    dist = {"Positive": 0, "Negative": 0, "Neutral": 0}
    for p in predictions:
        dist[p.sentiment_label] += 1

    return PlaygroundResponse(
        predictions=predictions,
        total=len(predictions),
        positive_count=dist["Positive"],
        negative_count=dist["Negative"],
        neutral_count=dist["Neutral"],
        gemini_summary=summary,
    )
