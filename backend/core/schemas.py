"""
backend/core/schemas.py
=======================
Shared Pydantic models used across the entire SentiPulse stack:
  - analyzer.py  (Gemini structured output enforcement)
  - weekly_pipeline.py (Supabase upsert payloads)
  - FastAPI route response models (Task 5)

Keeping schemas in one place means a single import in every module that
needs them, and Gemini's response_schema receives the same class the API
uses — no duplication, no drift.
"""
from __future__ import annotations

from typing import Optional
from pydantic import BaseModel, Field


# =============================================================================
# Gemini Structured Output Schema
# =============================================================================

class NegativeCritique(BaseModel):
    """
    Four-point structured breakdown of the dominant negative feedback pattern.
    All fields must be in English.
    """

    specific_issue: str = Field(
        ...,
        description=(
            "Clearly explain the main problem, complaint pattern, feature request, "
            "or product/service aspect that needs improvement."
        ),
    )
    context: str = Field(
        ...,
        description=(
            "Short reasoning based on review trends — e.g. recurring complaints, "
            "rating drop, or contrast with praised features."
        ),
    )
    next_steps: str = Field(
        ...,
        description=(
            "Concrete actionable recommendations: e.g. material quality fix, "
            "feature optimisation, shipping vendor evaluation, QC improvement, "
            "or pricing adjustment."
        ),
    )
    priority: str = Field(
        ...,
        description=(
            "Which issue has the highest impact on customer satisfaction or ratings "
            "if multiple issues exist. State it clearly in one sentence."
        ),
    )


class SentimentSummary(BaseModel):
    """
    Top-level Gemini structured executive summary returned for both the weekly
    batch pipeline and the live Playground endpoint.
    Stored as JSONB in weekly_summaries.gemini_summary.
    """

    what_is_good: str = Field(
        ...,
        description=(
            "Exactly one sentence in English recapping what is already good and "
            "must be maintained, based on the positive feedback."
        ),
    )
    negative_critique: NegativeCritique


# =============================================================================
# ANN Inference result (single text unit)
# =============================================================================

class PredictionResult(BaseModel):
    """Returned by InferenceEngine.predict() for a single cleaned text."""

    raw_text: str
    cleaned_text: str
    sentiment_label: str          # "Positive" | "Negative" | "Neutral"
    confidence: float = Field(..., ge=0.0, le=1.0)


# =============================================================================
# Playground API request / response shapes (used in Task 5)
# =============================================================================

class PlaygroundRequest(BaseModel):
    """Body accepted by POST /playground/analyze."""

    texts: list[str] = Field(
        ...,
        min_length=1,
        description="One or more raw comment/post strings to analyze.",
    )


class PlaygroundResponse(BaseModel):
    """Full response from the live Playground endpoint."""

    predictions: list[PredictionResult]
    total: int
    positive_count: int
    negative_count: int
    neutral_count: int
    gemini_summary: SentimentSummary


# =============================================================================
# Dashboard API response shape (used in Task 5)
# =============================================================================

class DashboardResponse(BaseModel):
    """Response from GET /dashboard/latest."""

    week_start: str                     # ISO date string "YYYY-MM-DD"
    source_channel: str
    total_analyzed: int
    positive_count: int
    negative_count: int
    neutral_count: int
    gemini_summary: Optional[SentimentSummary] = None
