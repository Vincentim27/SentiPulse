"""
backend/core/analyzer.py
========================
SentiPulse — Shared Inference & Gemini/Langflow Reasoning Module
================================================================

This module is the single reusable brain of SentiPulse. It is imported by:
  - weekly_pipeline.py  → batch inference + Gemini summary on Monday runs
  - FastAPI /playground/analyze → live stateless sandbox endpoint
  - Langflow custom component   → GenAI reasoning node in the visual flow

Two public classes are exposed:

  InferenceEngine
    Loads the saved Keras ANN model, TF-IDF vectorizer, and LabelEncoder
    once at construction time and exposes a predict() method for single or
    batch inference.  Thread-safe for use inside FastAPI's async workers
    because it only reads pre-loaded artifacts.

  GeminiAnalyzer
    Wraps the Google Gemini API with strict Pydantic structured output.
    Accepts a list of PredictionResult objects, groups them by label,
    and asks Gemini to return a SentimentSummary JSON object — enforced
    at the API level via response_schema so no post-processing parsing is
    needed.

Design principle: both classes are stateless after __init__ and can be
instantiated once at application startup (FastAPI lifespan) and reused
across requests.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Sequence

import joblib
import numpy as np

# ── Project path bootstrap ────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.core.config import (  # noqa: E402
    ANN_MODEL_PATH,
    GEMINI_API_KEY,
    GEMINI_MODEL,
    LABEL_ENCODER_PATH,
    TFIDF_VECTORIZER_PATH,
)
from backend.core.schemas import (  # noqa: E402
    NegativeCritique,
    PredictionResult,
    SentimentSummary,
)

# ── Text cleaning (reuse the same pipeline as train_ann.py) ──────────────────
# Import directly so this module has no circular dependency on the script
import re
import nltk
from nltk.corpus import stopwords

for _res in ("stopwords", "punkt", "punkt_tab"):
    nltk.download(_res, quiet=True)

_STOP_WORDS = set(stopwords.words("english"))
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_HTML_RE = re.compile(r"<[^>]+>")
_MENTION_RE = re.compile(r"@\w+")
_SUBREDDIT_RE = re.compile(r"r/\w+|u/\w+")
_SPECIAL_RE = re.compile(r"[^a-zA-Z\s]")
_WHITESPACE_RE = re.compile(r"\s{2,}")


def _clean(text: str) -> str:
    """Identical preprocessing used at training time — must stay in sync."""
    text = text.lower()
    text = _URL_RE.sub(" ", text)
    text = _HTML_RE.sub(" ", text)
    text = _MENTION_RE.sub(" ", text)
    text = _SUBREDDIT_RE.sub(" ", text)
    text = _SPECIAL_RE.sub(" ", text)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    tokens = [t for t in text.split() if t not in _STOP_WORDS and len(t) > 1]
    return " ".join(tokens)


log = logging.getLogger("sentipulse.analyzer")


# =============================================================================
# InferenceEngine — ANN prediction
# =============================================================================

class InferenceEngine:
    """
    Loads Keras ANN + TF-IDF + LabelEncoder artifacts once and exposes
    predict() for single or batch text inference.

    Usage:
        engine = InferenceEngine()
        results = engine.predict(["I love this!", "It crashed again."])
    """

    def __init__(self) -> None:
        # Lazy TF import so the module can be imported without TF installed
        # in environments that only run the scraper / Gemini parts.
        try:
            from tensorflow import keras  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "TensorFlow is required for InferenceEngine. "
                "Install it with: pip install tensorflow"
            ) from exc

        log.info("Loading ANN model from %s", ANN_MODEL_PATH)
        if not ANN_MODEL_PATH.exists():
            raise FileNotFoundError(
                f"ANN model not found at {ANN_MODEL_PATH}. "
                "Run scripts/train_ann.py first."
            )
        self._model = keras.models.load_model(str(ANN_MODEL_PATH))

        log.info("Loading TF-IDF vectorizer from %s", TFIDF_VECTORIZER_PATH)
        self._vectorizer = joblib.load(str(TFIDF_VECTORIZER_PATH))

        log.info("Loading LabelEncoder from %s", LABEL_ENCODER_PATH)
        self._encoder = joblib.load(str(LABEL_ENCODER_PATH))

        log.info("InferenceEngine ready. Classes: %s", list(self._encoder.classes_))

    def predict(self, texts: Sequence[str]) -> list[PredictionResult]:
        """
        Run ANN sentiment inference on one or more raw text strings.

        Args:
            texts: Raw strings (not pre-cleaned).

        Returns:
            List of PredictionResult — one per input, in the same order.
            Texts that become empty after cleaning are labelled "Neutral"
            with confidence 0.0 rather than raising an exception so that
            a single bad row cannot abort a full batch.
        """
        results: list[PredictionResult] = []

        # Clean in bulk, track which indices are non-empty
        cleaned: list[str] = [_clean(t) for t in texts]
        valid_indices = [i for i, c in enumerate(cleaned) if c.strip()]

        if not valid_indices:
            # All texts cleaned to empty — return Neutral stubs
            return [
                PredictionResult(
                    raw_text=texts[i],
                    cleaned_text="",
                    sentiment_label="Neutral",
                    confidence=0.0,
                )
                for i in range(len(texts))
            ]

        valid_cleaned = [cleaned[i] for i in valid_indices]

        # Vectorize in one batch call (much faster than row-by-row)
        X = self._vectorizer.transform(valid_cleaned).toarray().astype(np.float32)
        probs: np.ndarray = self._model.predict(X, verbose=0)   # (n, num_classes)
        pred_indices = np.argmax(probs, axis=1)
        labels: list[str] = list(
            self._encoder.inverse_transform(pred_indices)
        )
        confidences: list[float] = [
            float(probs[row, col]) for row, col in enumerate(pred_indices)
        ]

        # Build a lookup for valid results, fill empties with Neutral stubs
        valid_lookup: dict[int, PredictionResult] = {}
        for slot, orig_idx in enumerate(valid_indices):
            valid_lookup[orig_idx] = PredictionResult(
                raw_text=texts[orig_idx],
                cleaned_text=valid_cleaned[slot],
                sentiment_label=labels[slot],
                confidence=confidences[slot],
            )

        for i in range(len(texts)):
            if i in valid_lookup:
                results.append(valid_lookup[i])
            else:
                results.append(
                    PredictionResult(
                        raw_text=texts[i],
                        cleaned_text="",
                        sentiment_label="Neutral",
                        confidence=0.0,
                    )
                )

        return results


# =============================================================================
# GeminiAnalyzer — structured executive summary
# =============================================================================

class GeminiAnalyzer:
    """
    Wraps google-genai SDK to produce a SentimentSummary structured JSON
    object from a list of ANN-predicted texts.

    Gemini's `response_schema` parameter accepts a Pydantic model class and
    enforces the JSON structure at the API level — no manual parsing required.

    Usage:
        analyzer = GeminiAnalyzer()
        summary = analyzer.summarize(predictions)
    """

    # Prompt template — all instructions in English as required
    _SYSTEM_PROMPT = (
        "You are SentiPulse, a professional product and community feedback analyst. "
        "Your job is to read a batch of Reddit posts/comments that have already been "
        "classified into Positive, Negative, and Neutral sentiment categories, then "
        "produce a concise, actionable executive summary in strict English.\n\n"
        "Rules:\n"
        "1. 'what_is_good' must be exactly ONE sentence highlighting what is working "
        "well and should be maintained.\n"
        "2. 'negative_critique' must address the dominant pain points with "
        "specific_issue, context, next_steps, and priority.\n"
        "3. Never use bullet points, markdown formatting, or emojis in your output — "
        "plain prose only.\n"
        "4. All output must be in English.\n"
        "5. Base every claim strictly on the provided feedback — no hallucination."
    )

    def __init__(self) -> None:
        try:
            from google import genai  # type: ignore
            from google.genai import types  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "google-genai is required for GeminiAnalyzer. "
                "Install it with: pip install google-genai"
            ) from exc

        self._genai = genai
        self._types = types
        self._client = genai.Client(api_key=GEMINI_API_KEY)
        log.info("GeminiAnalyzer ready. Model: %s", GEMINI_MODEL)

    def _build_user_message(self, predictions: list[PredictionResult]) -> str:
        """
        Formats the prediction batch into a compact, token-efficient prompt.
        Groups by label and shows raw_text so Gemini has natural language context.
        """
        groups: dict[str, list[str]] = {
            "Positive": [],
            "Negative": [],
            "Neutral": [],
        }
        for p in predictions:
            groups[p.sentiment_label].append(p.raw_text)

        lines = ["Here is this week's classified feedback batch:\n"]
        for label, texts in groups.items():
            if not texts:
                continue
            lines.append(f"── {label.upper()} ({len(texts)} items) ──")
            # Cap at 40 items per category to stay within context window
            for t in texts[:40]:
                # Truncate individual texts to 300 chars to avoid token overflow
                lines.append(f"  • {t[:300]}")
            lines.append("")

        lines.append(
            "Based on the above feedback, write your structured executive summary."
        )
        return "\n".join(lines)

    def summarize(self, predictions: list[PredictionResult]) -> SentimentSummary:
        """
        Call Gemini with structured output enforced via response_schema.

        Args:
            predictions: Output from InferenceEngine.predict().

        Returns:
            A fully validated SentimentSummary Pydantic instance.

        Raises:
            RuntimeError: If Gemini returns an unparseable response after retries.
        """
        user_message = self._build_user_message(predictions)

        response = self._client.models.generate_content(
            model=GEMINI_MODEL,
            contents=user_message,
            config=self._types.GenerateContentConfig(
                system_instruction=self._SYSTEM_PROMPT,
                response_mime_type="application/json",
                response_schema=SentimentSummary,
                temperature=0.3,   # Low temp = deterministic, business-focused output
                max_output_tokens=1024,
            ),
        )

        # google-genai SDK automatically parses the JSON into the Pydantic model
        # when response_schema is a BaseModel subclass.
        parsed = response.parsed
        if parsed is None:
            # Fallback: attempt manual parse from raw text
            import json
            try:
                raw_json = json.loads(response.text)
                parsed = SentimentSummary(**raw_json)
            except Exception as exc:
                raise RuntimeError(
                    f"Gemini returned an unparseable response: {response.text!r}"
                ) from exc

        log.info("Gemini structured summary received successfully.")
        return parsed  # type: ignore[return-value]


# =============================================================================
# Convenience facade — used by weekly_pipeline.py and FastAPI
# =============================================================================

def run_analysis(
    texts: list[str],
    engine: InferenceEngine | None = None,
    analyzer: GeminiAnalyzer | None = None,
) -> tuple[list[PredictionResult], SentimentSummary]:
    """
    One-call facade: clean → ANN predict → Gemini summarize.

    Pass pre-constructed engine/analyzer instances from FastAPI's app state
    to avoid reloading artifacts on every request.  If None, new instances
    are created (useful for one-off scripts and testing).

    Returns:
        (predictions, summary) tuple ready for API response or Supabase upsert.
    """
    _engine = engine or InferenceEngine()
    _analyzer = analyzer or GeminiAnalyzer()

    predictions = _engine.predict(texts)
    summary = _analyzer.summarize(predictions)
    return predictions, summary
