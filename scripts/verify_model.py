"""
scripts/verify_model.py
=======================
Quick sanity check — loads saved artifacts and runs a few hand-crafted
sentences through the ANN to verify that labels and confidences look sane.
Run after train_ann.py completes:

    python scripts/verify_model.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.core.config import (  # noqa: E402
    ANN_MODEL_PATH,
    LABEL_ENCODER_PATH,
    TFIDF_VECTORIZER_PATH,
)

try:
    from tensorflow import keras  # type: ignore
except ImportError as exc:
    sys.exit(f"TensorFlow not installed: {exc}")


SAMPLE_TEXTS = [
    "This product is absolutely amazing, I love every feature!",
    "Terrible experience, the app crashes constantly and support is useless.",
    "It works fine. Nothing special, nothing terrible.",
    "Best purchase I've made this year. Highly recommend to everyone.",
    "Complete waste of money. Very disappointed.",
    "The interface is okay but could use some improvements.",
]


def main() -> None:
    print("\n── SentiPulse Model Verification ──────────────────────────")

    if not ANN_MODEL_PATH.exists():
        sys.exit(f"Model not found at {ANN_MODEL_PATH}. Run train_ann.py first.")

    print(f"Loading model     : {ANN_MODEL_PATH}")
    model = keras.models.load_model(str(ANN_MODEL_PATH))

    print(f"Loading vectorizer: {TFIDF_VECTORIZER_PATH}")
    vectorizer = joblib.load(str(TFIDF_VECTORIZER_PATH))

    print(f"Loading encoder   : {LABEL_ENCODER_PATH}")
    encoder = joblib.load(str(LABEL_ENCODER_PATH))

    print(f"\nClasses: {list(encoder.classes_)}\n")
    print(f"{'Text':<55} {'Label':<10} {'Confidence':>10}")
    print("-" * 80)

    for text in SAMPLE_TEXTS:
        vec = vectorizer.transform([text]).toarray().astype(np.float32)
        probs: np.ndarray = model.predict(vec, verbose=0)[0]
        idx = int(np.argmax(probs))
        label = encoder.inverse_transform([idx])[0]
        confidence = float(probs[idx])
        snippet = text[:52] + "…" if len(text) > 52 else text
        print(f"{snippet:<55} {label:<10} {confidence:>10.4f}")

    print("\n── Verification complete ───────────────────────────────────\n")


if __name__ == "__main__":
    main()
