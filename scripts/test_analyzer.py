"""
scripts/test_analyzer.py
========================
Standalone smoke test for InferenceEngine + GeminiAnalyzer.
Run after train_ann.py to confirm the full analysis chain works end-to-end:

    python scripts/test_analyzer.py

Requires:
  - models/ artifacts present (run train_ann.py first)
  - GEMINI_API_KEY set in .env
  - All packages in requirements.txt installed
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.core.analyzer import GeminiAnalyzer, InferenceEngine  # noqa: E402

SAMPLE_TEXTS = [
    "This tool has completely transformed how our team works. Incredible!",
    "The app crashes every time I try to export data. Unusable.",
    "Decent product, nothing groundbreaking but it gets the job done.",
    "Customer support is phenomenal — they resolved my issue in minutes.",
    "Pricing is way too high for what you actually get.",
    "The new dashboard update is clean and much easier to navigate.",
    "Missing basic features that every competitor offers. Very disappointed.",
    "Setup was straightforward and the documentation is excellent.",
    "Performance is sluggish even on a high-end machine. Needs optimisation.",
    "It's okay. I neither love it nor hate it.",
]


def main() -> None:
    print("\n══ SentiPulse Analyzer Smoke Test ══════════════════════════\n")

    # ── Step 1: ANN Inference ─────────────────────────────────────────────────
    print("Step 1 — Loading InferenceEngine and running ANN predictions…")
    engine = InferenceEngine()
    predictions = engine.predict(SAMPLE_TEXTS)

    print(f"\n{'Text':<55} {'Label':<10} {'Conf':>6}")
    print("─" * 76)
    for p in predictions:
        snippet = p.raw_text[:52] + "…" if len(p.raw_text) > 52 else p.raw_text
        print(f"{snippet:<55} {p.sentiment_label:<10} {p.confidence:>6.4f}")

    counts = {"Positive": 0, "Negative": 0, "Neutral": 0}
    for p in predictions:
        counts[p.sentiment_label] += 1
    print(f"\nDistribution: {counts}\n")

    # ── Step 2: Gemini Structured Summary ─────────────────────────────────────
    print("Step 2 — Calling GeminiAnalyzer for structured executive summary…")
    analyzer = GeminiAnalyzer()
    summary = analyzer.summarize(predictions)

    print("\n── Gemini Executive Summary ─────────────────────────────────")
    print(f"\n✅ What Is Good:\n   {summary.what_is_good}")
    print("\n⚠️  Negative Critique:")
    c = summary.negative_critique
    print(f"   Specific Issue : {c.specific_issue}")
    print(f"   Context        : {c.context}")
    print(f"   Next Steps     : {c.next_steps}")
    print(f"   Priority       : {c.priority}")

    print("\n── Raw JSON (copy-paste into Supabase test) ─────────────────")
    print(json.dumps(summary.model_dump(), indent=2))

    print("\n══ Smoke test passed ✓ ════════════════════════════════════════\n")


if __name__ == "__main__":
    main()
