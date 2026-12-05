"""
flows/sentipulse_langflow_component.py
=======================================
SentiPulse — Langflow Custom Component: GenAI Reasoning Node
=============================================================

HOW TO USE THIS IN LANGFLOW:
─────────────────────────────
1. Open your Langflow instance (local or cloud).
2. In the sidebar, click "Custom Components" → "New Component".
3. Paste this entire file into the code editor.
4. Click "Check & Save" — Langflow will register the component.
5. Drag "SentiPulseGeminiNode" from the custom components panel onto the canvas.
6. Wire it up:
     • predictions_json  ← Text Output from your upstream ANN prediction node
                           (JSON string: list of {raw_text, sentiment_label, ...})
     • gemini_api_key    ← Secret input (or pull from env via Langflow secrets)
     • gemini_model      ← Text input (default: gemini-2.0-flash)
7. The node outputs:
     • summary_json      → Full SentimentSummary JSON string
     • what_is_good      → Plain text, ready to pipe into a display node
     • negative_critique → JSON string of the 4-point breakdown

INTEGRATION PATTERN IN A FULL LANGFLOW PIPELINE:
  [Reddit Scraper Node]
       ↓ raw_texts (JSON list)
  [ANN Inference Node]           ← custom or Python Function node
       ↓ predictions_json
  [SentiPulseGeminiNode]         ← this file
       ↓ summary_json
  [Supabase Upsert Node / Output Display Node]

EXPORTING THE FLOW:
  After wiring, click "Export" (top-right) → "Export Flow as JSON".
  Save the file to flows/sentipulse_flow.json in your repo.
  weekly_pipeline.py can invoke this flow via Langflow's REST API
  (see flows/langflow_client.py).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

# ── Langflow base class import ────────────────────────────────────────────────
# Langflow injects its own environment; this guard lets the file be imported
# stand-alone for testing without a running Langflow instance.
try:
    from langflow.custom import Component  # type: ignore
    from langflow.io import MessageTextInput, Output, SecretStrInput  # type: ignore
    from langflow.schema import Data  # type: ignore
    _LANGFLOW_AVAILABLE = True
except ImportError:
    # Create lightweight stubs so the file is importable outside Langflow
    class Component:  # type: ignore
        pass
    class Data:  # type: ignore
        def __init__(self, **kw): self.__dict__.update(kw)
    MessageTextInput = SecretStrInput = Output = None
    _LANGFLOW_AVAILABLE = False

# ── SentiPulse imports (resolve path so the component works from flows/) ──────
_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

from backend.core.schemas import PredictionResult, SentimentSummary  # noqa: E402


class SentiPulseGeminiNode(Component):
    """
    Langflow Custom Component — Gemini Structured Summary Node.

    Accepts a JSON string of ANN predictions and returns a structured
    SentimentSummary using the Gemini API with Pydantic response_schema.
    """

    display_name = "SentiPulse — Gemini Summary Node"
    description = (
        "Takes ANN-classified Reddit predictions and produces a structured "
        "English executive summary via Gemini API (Pydantic structured output)."
    )
    icon = "brain"
    name = "SentiPulseGeminiNode"

    # ── Component inputs ──────────────────────────────────────────────────────
    inputs = [
        MessageTextInput(
            name="predictions_json",
            display_name="Predictions JSON",
            info=(
                "JSON string: list of objects with keys "
                "raw_text, cleaned_text, sentiment_label, confidence."
            ),
            required=True,
        ),
        SecretStrInput(
            name="gemini_api_key",
            display_name="Gemini API Key",
            info="Your Google AI Studio API key.",
            required=True,
        ),
        MessageTextInput(
            name="gemini_model",
            display_name="Gemini Model",
            info="Gemini model ID to use (e.g. gemini-2.0-flash).",
            value="gemini-2.0-flash",
            required=False,
        ),
    ]

    # ── Component outputs ─────────────────────────────────────────────────────
    outputs = [
        Output(
            display_name="Summary JSON",
            name="summary_json",
            method="build_summary_json",
        ),
        Output(
            display_name="What Is Good",
            name="what_is_good",
            method="build_what_is_good",
        ),
        Output(
            display_name="Negative Critique JSON",
            name="negative_critique",
            method="build_negative_critique",
        ),
    ]

    # ── Internal helper: run Gemini once and cache the result ─────────────────
    def _get_summary(self) -> SentimentSummary:
        """Parse inputs, call Gemini, return validated SentimentSummary."""
        if hasattr(self, "_cached_summary"):
            return self._cached_summary  # type: ignore[return-value]

        # Parse predictions from upstream JSON
        raw_list: list[dict] = json.loads(self.predictions_json)
        predictions = [PredictionResult(**item) for item in raw_list]

        # Inline GeminiAnalyzer logic (avoids import side-effects in Langflow env)
        from google import genai  # type: ignore
        from google.genai import types  # type: ignore

        client = genai.Client(api_key=self.gemini_api_key)
        model_id = self.gemini_model or "gemini-2.0-flash"

        # Build compact prompt
        groups: dict[str, list[str]] = {"Positive": [], "Negative": [], "Neutral": []}
        for p in predictions:
            groups[p.sentiment_label].append(p.raw_text)

        lines = ["Classified Reddit feedback batch:\n"]
        for label, texts in groups.items():
            if texts:
                lines.append(f"── {label.upper()} ({len(texts)}) ──")
                for t in texts[:40]:
                    lines.append(f"  • {t[:300]}")
                lines.append("")
        lines.append("Produce your structured executive summary.")
        user_message = "\n".join(lines)

        system_prompt = (
            "You are SentiPulse, a professional feedback analyst. "
            "Summarize the provided feedback in strict English. "
            "'what_is_good' must be exactly one sentence. "
            "All fields must be plain prose, no markdown, no emojis."
        )

        response = client.models.generate_content(
            model=model_id,
            contents=user_message,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                response_mime_type="application/json",
                response_schema=SentimentSummary,
                temperature=0.3,
                max_output_tokens=1024,
            ),
        )

        summary = response.parsed
        if summary is None:
            summary = SentimentSummary(**json.loads(response.text))

        self._cached_summary = summary
        return summary

    # ── Output builders ───────────────────────────────────────────────────────
    def build_summary_json(self) -> Data:
        """Returns the full SentimentSummary as a JSON Data object."""
        summary = self._get_summary()
        return Data(value=summary.model_dump_json(indent=2))

    def build_what_is_good(self) -> Data:
        """Returns the single positive recap sentence as plain text."""
        summary = self._get_summary()
        return Data(value=summary.what_is_good)

    def build_negative_critique(self) -> Data:
        """Returns the 4-point NegativeCritique as a JSON Data object."""
        summary = self._get_summary()
        return Data(value=summary.negative_critique.model_dump_json(indent=2))
