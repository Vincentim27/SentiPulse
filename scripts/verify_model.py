"""
scripts/verify_model.py
=======================
Sanity check using the real InferenceEngine path (backend.core.analyzer).
Runs negation and polarity probes and warns if "not good" is predicted Positive.

Usage:
    python scripts/verify_model.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.core.analyzer import InferenceEngine  # noqa: E402

PROBE_TEXTS = [
    "not good",
    "not bad at all",
    "this is not what I expected",
    "never works",
    "I love it",
    "it exists",
    "This product is absolutely amazing, I love every feature!",
    "Terrible experience, the app crashes constantly and support is useless.",
]


def main() -> None:
    print("\n── SentiPulse Model Verification (InferenceEngine) ────────")
    engine = InferenceEngine()
    results = engine.predict(PROBE_TEXTS)

    print(f"\n{'Text':<55} {'Label':<10} {'Confidence':>10}")
    print("-" * 80)

    for res in results:
        snippet = res.raw_text[:52] + "…" if len(res.raw_text) > 52 else res.raw_text
        print(f"{snippet:<55} {res.sentiment_label:<10} {res.confidence:>10.4f}")

    not_good_res = results[0]
    if not_good_res.sentiment_label == "Positive":
        print(
            f"\nWARNING: 'not good' was predicted Positive "
            f"(confidence={not_good_res.confidence:.4f})!"
        )

    print("\n── Verification complete ───────────────────────────────────\n")


if __name__ == "__main__":
    main()
