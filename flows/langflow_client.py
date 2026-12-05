"""
flows/langflow_client.py
========================
SentiPulse — Langflow REST API Client
======================================

Provides a lightweight wrapper around Langflow's `/api/v1/run/{flow_id}`
endpoint so that weekly_pipeline.py can optionally invoke the visual
Langflow flow instead of calling GeminiAnalyzer directly.

WHEN TO USE THIS vs. analyzer.py directly:
  - Use `analyzer.py` GeminiAnalyzer for production / CI environments where
    a full Langflow server is not running.
  - Use this client when you want to demonstrate or test the Langflow
    visual flow during development or demos.

ENVIRONMENT VARIABLES REQUIRED (add to .env):
  LANGFLOW_BASE_URL=http://localhost:7860   # or your cloud Langflow URL
  LANGFLOW_FLOW_ID=your-flow-uuid-here
  LANGFLOW_API_KEY=your-langflow-api-key   # only if auth is enabled

GETTING YOUR FLOW ID:
  1. Open Langflow → find your SentiPulse flow.
  2. Click the "⋮" menu → "API" → copy the UUID from the cURL example.
     It looks like: /api/v1/run/3a7f8c12-...
"""
from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.core.schemas import PredictionResult, SentimentSummary  # noqa: E402

log = logging.getLogger("sentipulse.langflow_client")


class LangflowClient:
    """
    Thin HTTP client for Langflow's run endpoint.

    Usage:
        client = LangflowClient()
        summary = client.run_sentipulse_flow(predictions)
    """

    def __init__(
        self,
        base_url: str | None = None,
        flow_id: str | None = None,
        api_key: str | None = None,
        timeout: float = 60.0,
    ) -> None:
        self.base_url = (
            base_url
            or os.getenv("LANGFLOW_BASE_URL", "http://localhost:7860")
        ).rstrip("/")
        self.flow_id = flow_id or os.getenv("LANGFLOW_FLOW_ID", "")
        self.api_key = api_key or os.getenv("LANGFLOW_API_KEY", "")
        self.timeout = timeout

        if not self.flow_id:
            raise ValueError(
                "LANGFLOW_FLOW_ID is not set. "
                "Add it to .env or pass flow_id= explicitly."
            )

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["x-api-key"] = self.api_key
        return headers

    def run_sentipulse_flow(
        self, predictions: list[PredictionResult]
    ) -> SentimentSummary:
        """
        POST predictions to the Langflow flow and return a parsed
        SentimentSummary.

        The Langflow flow must have a component that accepts
        'predictions_json' as an input tweak (the SentiPulseGeminiNode).

        Args:
            predictions: Output from InferenceEngine.predict().

        Returns:
            Validated SentimentSummary Pydantic instance.

        Raises:
            httpx.HTTPStatusError: On non-2xx responses.
            RuntimeError: If the flow output cannot be parsed.
        """
        predictions_json = json.dumps(
            [p.model_dump() for p in predictions], ensure_ascii=False
        )

        # Langflow's /run endpoint accepts tweaks to override component inputs
        payload: dict[str, Any] = {
            "input_value": predictions_json,
            "input_type": "text",
            "output_type": "text",
            "tweaks": {
                "SentiPulseGeminiNode-1": {
                    "predictions_json": predictions_json
                }
            },
        }

        url = f"{self.base_url}/api/v1/run/{self.flow_id}"
        log.info("Invoking Langflow flow: %s", url)

        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(url, json=payload, headers=self._headers())
            resp.raise_for_status()

        data = resp.json()

        # Navigate Langflow's response envelope to find the output text
        try:
            outputs = data["outputs"][0]["outputs"]
            # Find the output named "summary_json"
            summary_text: str | None = None
            for out in outputs:
                results = out.get("results", {})
                if "summary_json" in results:
                    summary_text = results["summary_json"].get("value")
                    break
                # Fallback: grab first text result
                if summary_text is None and "message" in results:
                    summary_text = results["message"].get("value")

            if not summary_text:
                raise ValueError("Could not locate summary_json in Langflow output.")

            parsed = SentimentSummary.model_validate_json(summary_text)
            log.info("Langflow flow returned valid SentimentSummary.")
            return parsed

        except (KeyError, IndexError, ValueError) as exc:
            raise RuntimeError(
                f"Failed to parse Langflow response: {exc}\n"
                f"Raw response: {json.dumps(data, indent=2)[:500]}"
            ) from exc
