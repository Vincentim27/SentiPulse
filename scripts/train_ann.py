"""
scripts/train_ann.py
====================
SentiPulse — Labeled Dataset Loader + Preprocessing + Keras ANN Trainer
========================================================================

Trains the 3-class sentiment ANN on labeled public datasets (default:
Hugging Face `tweet_eval/sentiment`, optionally augmented with a balanced
subsample of `yelp_review_full` on TRAIN only, or an offline `--csv` file).

Key guarantees:
  - Uses shared `backend.core.preprocessing.clean_text` (no duplicate logic)
  - Fits TF-IDF vectorizer on TRAIN ONLY (zero data leakage)
  - Uses a `keras.utils.Sequence` to densify one batch at a time
  - Computes balanced class weights and evaluates on TEST exactly once
  - Reports VADER macro-F1 on raw TEST texts purely as an external baseline
  - Writes `models/metrics.json` and saves artifacts atomically

Usage:
    python scripts/train_ann.py
    python scripts/train_ann.py --epochs 5 --max-train 5000
    python scripts/train_ann.py --extra-reviews --extra-n 20000
    python scripts/train_ann.py --csv data/labeled.csv
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import nltk
import numpy as np
import pandas as pd
import scipy.sparse as sp
import sklearn
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight

# ── Keras / TensorFlow (training-only) ────────────────────────────────────────
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import callbacks, layers  # type: ignore[attr-defined]
except ImportError as exc:
    sys.exit(f"TensorFlow is not installed. Run: pip install -r requirements-train.txt\n{exc}")

# ── Project paths ─────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.core.config import (  # noqa: E402
    ANN_MODEL_PATH,
    LABEL_ENCODER_PATH,
    TFIDF_VECTORIZER_PATH,
)
from backend.core.preprocessing import clean_text  # noqa: E402

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("sentipulse.train")

SEED = 42
_TWEET_EVAL_LABEL_MAP = {0: "Negative", 1: "Neutral", 2: "Positive"}
_YELP_LABEL_MAP = {
    0: "Negative",
    1: "Negative",
    2: "Neutral",
    3: "Positive",
    4: "Positive",
}


def set_seeds(seed: int = SEED) -> None:
    """Set deterministic seeds for Python, NumPy, and TensorFlow."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


# =============================================================================
# SECTION 1 — Dataset Loading
# =============================================================================

def _balanced_subsample(
    df: pd.DataFrame,
    n_total: int,
    seed: int = SEED,
) -> pd.DataFrame:
    """Return a class-balanced subsample of up to `n_total` rows."""
    classes = sorted(df["label"].unique())
    per_class = max(1, n_total // len(classes))
    parts: list[pd.DataFrame] = []
    for cls in classes:
        cls_df = df[df["label"] == cls]
        take = min(per_class, len(cls_df))
        parts.append(cls_df.sample(n=take, random_state=seed))
    return pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def load_training_data(
    csv_path: Path | None = None,
    extra_reviews: bool = False,
    extra_n: int = 20_000,
    max_train: int | None = None,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    """
    Load labeled train/val/test DataFrames with columns ['raw_text', 'label'].

    Returns:
        (train_df, val_df, test_df, dataset_names)
    """
    dataset_names: list[str] = []

    if csv_path is not None:
        log.info("Loading offline CSV dataset from %s", csv_path)
        df = pd.read_csv(csv_path)
        if not {"text", "label"}.issubset(df.columns):
            raise ValueError("CSV must contain 'text' and 'label' columns.")
        df = df[["text", "label"]].rename(columns={"text": "raw_text"}).dropna()
        df["raw_text"] = df["raw_text"].astype(str)
        df["label"] = df["label"].astype(str)

        train_df, temp_df = train_test_split(
            df, test_size=0.30, random_state=seed, stratify=df["label"]
        )
        val_df, test_df = train_test_split(
            temp_df, test_size=0.50, random_state=seed, stratify=temp_df["label"]
        )
        dataset_names.append(f"csv:{csv_path.name}")
    else:
        from datasets import load_dataset  # type: ignore

        log.info("Loading Hugging Face dataset: tweet_eval / sentiment")
        try:
            ds = load_dataset("tweet_eval", "sentiment")
        except Exception as exc:
            log.warning("tweet_eval failed (%s); retrying with cardiffnlp/tweet_eval", exc)
            ds = load_dataset("cardiffnlp/tweet_eval", "sentiment")
        dataset_names.append("tweet_eval/sentiment")

        def _to_df(split_name: str) -> pd.DataFrame:
            split = ds[split_name]
            return pd.DataFrame(
                {
                    "raw_text": [str(t) for t in split["text"]],
                    "label": [_TWEET_EVAL_LABEL_MAP[int(y)] for y in split["label"]],
                }
            )

        train_df = _to_df("train")
        val_df = _to_df("validation")
        test_df = _to_df("test")

        if extra_reviews:
            log.info(
                "Loading yelp_review_full (balanced subsample=%d, TRAIN only)…",
                extra_n,
            )
            try:
                yelp_ds = load_dataset("yelp_review_full", split="train")
            except Exception as exc:
                log.warning("yelp_review_full failed (%s); retrying with Yelp/yelp_review_full", exc)
                yelp_ds = load_dataset("Yelp/yelp_review_full", split="train")
            yelp_df = pd.DataFrame(
                {
                    "raw_text": [str(t) for t in yelp_ds["text"]],
                    "label": [_YELP_LABEL_MAP[int(y)] for y in yelp_ds["label"]],
                }
            )
            yelp_sub = _balanced_subsample(yelp_df, n_total=extra_n, seed=seed)
            train_df = pd.concat([train_df, yelp_sub], ignore_index=True)
            train_df = train_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
            dataset_names.append(f"yelp_review_full(n={len(yelp_sub)})")

    if max_train is not None and max_train > 0 and len(train_df) > max_train:
        log.info("Capping train split from %d to %d rows (--max-train)", len(train_df), max_train)
        train_df = train_df.sample(n=max_train, random_state=seed).reset_index(drop=True)

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    log.info(
        "Loaded splits — train: %d | val: %d | test: %d | datasets: %s",
        len(train_df),
        len(val_df),
        len(test_df),
        dataset_names,
    )
    return train_df, val_df, test_df, dataset_names


def _clean_split(df: pd.DataFrame, split_name: str) -> pd.DataFrame:
    """Apply shared clean_text and drop rows that become empty."""
    out = df.copy()
    out["cleaned_text"] = [clean_text(t) for t in out["raw_text"]]
    before = len(out)
    out = out[out["cleaned_text"].str.strip().astype(bool)].reset_index(drop=True)
    dropped = before - len(out)
    if dropped > 0:
        log.info("  %s: dropped %d empty rows after cleaning (%d remain)", split_name, dropped, len(out))
    return out



# =============================================================================
# SECTION 2 — Batch Sequence (avoids giant dense matrix)
# =============================================================================

class SparseTfidfSequence(keras.utils.Sequence):
    """Yields dense float32 batches on the fly from a sparse CSR matrix."""

    def __init__(
        self,
        X_sparse: sp.csr_matrix,
        y: np.ndarray | None = None,
        batch_size: int = 64,
        shuffle: bool = False,
        seed: int = SEED,
    ) -> None:
        super().__init__()
        self.X_sparse = X_sparse
        self.y = y
        self.batch_size = batch_size
        self.shuffle = shuffle
        self._rng = np.random.default_rng(seed)
        self.indices = np.arange(X_sparse.shape[0])
        if self.shuffle:
            self._rng.shuffle(self.indices)

    def __len__(self) -> int:
        return int(np.ceil(self.X_sparse.shape[0] / self.batch_size))

    def __getitem__(self, idx: int) -> Any:
        start = idx * self.batch_size
        end = min((idx + 1) * self.batch_size, self.X_sparse.shape[0])
        batch_idx = self.indices[start:end]
        X_batch = self.X_sparse[batch_idx].toarray().astype(np.float32)
        if self.y is None:
            return X_batch
        return X_batch, self.y[batch_idx]

    def on_epoch_end(self) -> None:
        if self.shuffle:
            self._rng.shuffle(self.indices)


# =============================================================================
# SECTION 3 — Keras ANN Definition
# =============================================================================

def build_ann(input_dim: int, num_classes: int) -> keras.Model:
    """
    Lightweight 3-layer Dense ANN for multi-class text sentiment:

    Architecture:
      Input  -> Dense(256, ReLU) -> BatchNorm -> Dropout(0.4)
             -> Dense(128, ReLU) -> BatchNorm -> Dropout(0.3)
             -> Dense(64,  ReLU) -> Dropout(0.2)
             -> Dense(num_classes, Softmax)
    """
    model = keras.Sequential(
        [
            layers.Input(shape=(input_dim,)),
            layers.Dense(256, activation="relu"),
            layers.BatchNormalization(),
            layers.Dropout(0.4),
            layers.Dense(128, activation="relu"),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            layers.Dense(64, activation="relu"),
            layers.Dropout(0.2),
            layers.Dense(num_classes, activation="softmax"),
        ],
        name="sentipulse_ann",
    )

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary(print_fn=log.info)
    return model


# =============================================================================
# SECTION 4 — VADER Baseline (evaluation-only)
# =============================================================================

def compute_vader_baseline(raw_texts: list[str], true_labels: list[str]) -> float:
    """Compute VADER macro-F1 on raw test texts as an external baseline."""
    nltk.download("vader_lexicon", quiet=True)
    sia = SentimentIntensityAnalyzer()
    preds: list[str] = []
    for text in raw_texts:
        score = sia.polarity_scores(text)["compound"]
        if score >= 0.05:
            preds.append("Positive")
        elif score <= -0.05:
            preds.append("Negative")
        else:
            preds.append("Neutral")
    return float(f1_score(true_labels, preds, average="macro", zero_division=0))


# =============================================================================
# SECTION 5 — Atomic Artifact Persistence
# =============================================================================

def _atomic_save_keras(model: keras.Model, target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.stem}.tmp{target_path.suffix}")
    model.save(str(tmp_path))
    os.replace(tmp_path, target_path)


def _atomic_save_joblib(obj: Any, target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.stem}.tmp{target_path.suffix}")
    joblib.dump(obj, str(tmp_path))
    os.replace(tmp_path, target_path)


def _atomic_save_json(payload: dict[str, Any], target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.stem}.tmp{target_path.suffix}")
    with tmp_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    os.replace(tmp_path, target_path)



# =============================================================================
# SECTION 6 — Main Training & Evaluation Flow
# =============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train SentiPulse Keras ANN")
    parser.add_argument("--extra-reviews", action="store_true", help="Augment TRAIN with balanced yelp_review_full subsample")
    parser.add_argument("--extra-n", type=int, default=20_000, help="Number of extra Yelp rows for TRAIN (default: 20000)")
    parser.add_argument("--csv", type=Path, default=None, help="Offline CSV fallback (columns: text,label)")
    parser.add_argument("--max-train", type=int, default=None, help="Cap training rows (for smoke runs)")
    parser.add_argument("--epochs", type=int, default=30, help="Maximum training epochs (default: 30)")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size (default: 64)")
    parser.add_argument("--max-features", type=int, default=5000, help="TF-IDF max_features (default: 5000)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seeds(SEED)

    log.info("=" * 60)
    log.info("SentiPulse — ANN Training Pipeline")
    log.info("=" * 60)

    train_df, val_df, test_df, dataset_names = load_training_data(
        csv_path=args.csv,
        extra_reviews=args.extra_reviews,
        extra_n=args.extra_n,
        max_train=args.max_train,
        seed=SEED,
    )

    train_df = _clean_split(train_df, "train")
    val_df = _clean_split(val_df, "validation")
    test_df = _clean_split(test_df, "test")

    # Fit TF-IDF on TRAIN ONLY
    log.info("Fitting TF-IDF vectorizer on TRAIN only (max_features=%d)…", args.max_features)
    vectorizer = TfidfVectorizer(
        max_features=args.max_features,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
        strip_accents="unicode",
        analyzer="word",
    )
    X_train = vectorizer.fit_transform(train_df["cleaned_text"])
    X_val = vectorizer.transform(val_df["cleaned_text"])
    X_test = vectorizer.transform(test_df["cleaned_text"])

    encoder = LabelEncoder()
    y_train = encoder.fit_transform(train_df["label"])
    y_val = encoder.transform(val_df["label"])
    y_test = encoder.transform(test_df["label"])

    classes = list(encoder.classes_)
    num_classes = len(classes)
    n_features = X_train.shape[1]
    log.info("Features: %d | Classes: %s", n_features, classes)

    # Balanced class weights
    weights = compute_class_weight(
        class_weight="balanced",
        classes=np.unique(y_train),
        y=y_train,
    )
    class_weight = {int(c): float(w) for c, w in zip(np.unique(y_train), weights)}
    log.info("Class weights: %s", class_weight)

    train_seq = SparseTfidfSequence(X_train, y_train, batch_size=args.batch_size, shuffle=True, seed=SEED)
    val_seq = SparseTfidfSequence(X_val, y_val, batch_size=args.batch_size, shuffle=False, seed=SEED)
    test_seq = SparseTfidfSequence(X_test, y=None, batch_size=args.batch_size, shuffle=False, seed=SEED)

    model = build_ann(input_dim=n_features, num_classes=num_classes)

    early_stop = callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
        verbose=1,
    )
    reduce_lr = callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=1e-6,
        verbose=1,
    )


    history = model.fit(
        train_seq,
        validation_data=val_seq,
        epochs=args.epochs,
        class_weight=class_weight,
        callbacks=[early_stop, reduce_lr],
        verbose=2,
    )

    # Evaluate on TEST exactly once
    probs = model.predict(test_seq, verbose=0)
    y_pred = np.argmax(probs, axis=1)

    acc = float(accuracy_score(y_test, y_pred))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    report = classification_report(
        y_test,
        y_pred,
        output_dict=True,
        target_names=classes,
        zero_division=0,
    )
    per_class = {
        cls: {
            "precision": float(report[cls]["precision"]),
            "recall": float(report[cls]["recall"]),
            "f1": float(report[cls]["f1-score"]),
            "support": int(report[cls]["support"]),
        }
        for cls in classes
    }
    cm = confusion_matrix(y_test, y_pred).tolist()

    vader_f1 = compute_vader_baseline(
        test_df["raw_text"].tolist(),
        test_df["label"].tolist(),
    )

    metrics_payload: dict[str, Any] = {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "per_class": per_class,
        "confusion_matrix": cm,
        "class_order": classes,
        "vader_baseline_macro_f1": vader_f1,
        "datasets": dataset_names,
        "n_train": int(len(train_df)),
        "n_val": int(len(val_df)),
        "n_test": int(len(test_df)),
        "n_features": int(n_features),
        "epochs_run": int(len(history.history.get("loss", []))),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "versions": {
            "python": sys.version.split()[0],
            "tensorflow": tf.__version__,
            "sklearn": sklearn.__version__,
            "numpy": np.__version__,
        },
    }

    metrics_path = ROOT / "models" / "metrics.json"
    _atomic_save_json(metrics_payload, metrics_path)
    _atomic_save_keras(model, ANN_MODEL_PATH)
    _atomic_save_joblib(vectorizer, TFIDF_VECTORIZER_PATH)
    _atomic_save_joblib(encoder, LABEL_ENCODER_PATH)

    log.info(
        "Done — accuracy=%.4f | macro_f1=%.4f | vader_macro_f1=%.4f",
        acc,
        macro_f1,
        vader_f1,
    )


if __name__ == "__main__":
    main()

