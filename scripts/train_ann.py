"""
scripts/train_ann.py
====================
SentiPulse — Reddit Scraper + Text Preprocessing + Keras ANN Trainer
=====================================================================

Run this script ONCE to:
  1. Scrape English posts/comments from configured subreddits via Reddit's
     public JSON API (no OAuth required for read-only access to public subs).
  2. Auto-label each text with a lexicon-based heuristic (VADER-style rules
     using NLTK SentimentIntensityAnalyzer) to generate initial training labels
     — removing the need for a hand-labelled dataset at bootstrap time.
  3. Clean and tokenize text with NLTK + Regex.
  4. Vectorize with TF-IDF and encode labels with LabelEncoder.
  5. Train a lightweight 3-layer Dense ANN with Keras.
  6. Save model artifacts to models/ so weekly_pipeline.py and analyzer.py
     can load them for inference.

Usage:
    cd /path/to/SentiPulse
    python scripts/train_ann.py

Requirements: all packages in requirements.txt must be installed.
"""
from __future__ import annotations

import re
import sys
import time
import logging
from pathlib import Path

import joblib
import nltk
import numpy as np
import pandas as pd
import requests
from nltk.corpus import stopwords
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from tqdm import tqdm

# ── Keras / TensorFlow ────────────────────────────────────────────────────────
# Import keras from tensorflow to stay compatible with TF 2.x and TF 2.16+
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, callbacks  # type: ignore[attr-defined]
except ImportError as exc:
    sys.exit(f"TensorFlow is not installed. Run: pip install tensorflow\n{exc}")

# ── Project paths ─────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.core.config import (  # noqa: E402
    ANN_MODEL_PATH,
    LABEL_ENCODER_PATH,
    REDDIT_POST_LIMIT,
    REDDIT_SUBREDDITS,
    REDDIT_USER_AGENT,
    TFIDF_VECTORIZER_PATH,
)

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("sentipulse.train")

# ── NLTK bootstrap (download once) ───────────────────────────────────────────
for _resource in ("vader_lexicon", "stopwords", "punkt", "punkt_tab"):
    nltk.download(_resource, quiet=True)

STOP_WORDS = set(stopwords.words("english"))


# =============================================================================
# SECTION 1 — Reddit Scraper
# =============================================================================

def _reddit_headers() -> dict[str, str]:
    """Return headers for Reddit's public JSON API."""
    return {
        "User-Agent": REDDIT_USER_AGENT,
        "Accept": "application/json",
    }


def _fetch_subreddit_posts(subreddit: str, limit: int = 100) -> list[dict]:
    """
    Fetch up to `limit` hot posts from a subreddit using Reddit's public
    JSON endpoint.  Paginates using `after` tokens to exceed the 100-per-page
    cap when limit > 100.

    Returns a list of dicts with keys: source_id, raw_text, source_channel.
    """
    base_url = f"https://www.reddit.com/r/{subreddit}/hot.json"
    headers = _reddit_headers()
    records: list[dict] = []
    after: str | None = None
    fetched = 0
    page_size = min(limit, 100)  # Reddit caps at 100 per request

    log.info("Scraping r/%s (target=%d posts)…", subreddit, limit)

    while fetched < limit:
        params: dict[str, str | int] = {"limit": page_size, "raw_json": 1}
        if after:
            params["after"] = after

        try:
            resp = requests.get(
                base_url, headers=headers, params=params, timeout=15
            )
            resp.raise_for_status()
        except requests.RequestException as exc:
            log.warning("Request failed for r/%s: %s — skipping page.", subreddit, exc)
            break

        data = resp.json().get("data", {})
        children = data.get("children", [])
        if not children:
            break

        for child in children:
            post = child.get("data", {})

            # Build a composite text: title + selftext body (if any)
            title = post.get("title", "").strip()
            body = post.get("selftext", "").strip()
            # Exclude deleted / removed / empty posts
            if body in ("[deleted]", "[removed]", ""):
                combined = title
            else:
                combined = f"{title}. {body}"

            if not combined:
                continue

            records.append(
                {
                    "source_id": post.get("name", ""),   # e.g. "t3_abc123"
                    "raw_text": combined,
                    "source_channel": subreddit,
                }
            )
            fetched += 1
            if fetched >= limit:
                break

        after = data.get("after")
        if not after:
            break  # No more pages

        time.sleep(1.0)  # Be polite to Reddit's servers

    log.info("  → Collected %d records from r/%s.", len(records), subreddit)
    return records


def scrape_reddit(subreddits: list[str], limit_per_sub: int) -> pd.DataFrame:
    """Scrape multiple subreddits and return a deduplicated DataFrame."""
    all_records: list[dict] = []
    for sub in subreddits:
        all_records.extend(_fetch_subreddit_posts(sub, limit_per_sub))

    df = pd.DataFrame(all_records)
    before = len(df)
    df.drop_duplicates(subset="source_id", inplace=True)
    df.reset_index(drop=True, inplace=True)
    log.info(
        "Total scraped: %d rows — %d duplicates removed → %d unique records.",
        before,
        before - len(df),
        len(df),
    )
    return df


# =============================================================================
# SECTION 2 — Text Preprocessing
# =============================================================================

# Compiled patterns for speed
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_HTML_RE = re.compile(r"<[^>]+>")
_MENTION_RE = re.compile(r"@\w+")
_SUBREDDIT_RE = re.compile(r"r/\w+|u/\w+")
_SPECIAL_RE = re.compile(r"[^a-zA-Z\s]")
_WHITESPACE_RE = re.compile(r"\s{2,}")


def clean_text(text: str) -> str:
    """
    Normalize raw Reddit text for TF-IDF vectorization:
      1. Lowercase
      2. Strip URLs, HTML tags, @mentions, r/ and u/ references
      3. Remove non-alphabetic characters (keep spaces)
      4. Tokenize, remove stopwords, re-join
    Returns a single cleaned string.
    """
    text = text.lower()
    text = _URL_RE.sub(" ", text)
    text = _HTML_RE.sub(" ", text)
    text = _MENTION_RE.sub(" ", text)
    text = _SUBREDDIT_RE.sub(" ", text)
    text = _SPECIAL_RE.sub(" ", text)
    text = _WHITESPACE_RE.sub(" ", text).strip()

    tokens = [t for t in text.split() if t not in STOP_WORDS and len(t) > 1]
    return " ".join(tokens)


def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Add a cleaned_text column and drop rows that become empty after cleaning."""
    log.info("Cleaning text for %d records…", len(df))
    tqdm.pandas(desc="Cleaning")
    df["cleaned_text"] = df["raw_text"].progress_apply(clean_text)
    df = df[df["cleaned_text"].str.strip().astype(bool)].copy()
    df.reset_index(drop=True, inplace=True)
    log.info("  → %d records remain after cleaning.", len(df))
    return df


# =============================================================================
# SECTION 3 — Heuristic Auto-Labelling (VADER)
# =============================================================================

_vader = SentimentIntensityAnalyzer()


def auto_label(text: str) -> str:
    """
    Use NLTK VADER compound score to assign an initial training label.

    Thresholds (industry-standard):
      compound >= 0.05  → Positive
      compound <= -0.05 → Negative
      else              → Neutral
    """
    score = _vader.polarity_scores(text)["compound"]
    if score >= 0.05:
        return "Positive"
    if score <= -0.05:
        return "Negative"
    return "Neutral"


def label_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Add a sentiment_label column using VADER heuristic."""
    log.info("Auto-labelling with VADER…")
    tqdm.pandas(desc="Labelling")
    df["sentiment_label"] = df["raw_text"].progress_apply(auto_label)

    dist = df["sentiment_label"].value_counts().to_dict()
    log.info("  → Label distribution: %s", dist)
    return df


# =============================================================================
# SECTION 4 — TF-IDF Vectorization & Label Encoding
# =============================================================================

def build_features(
    df: pd.DataFrame,
    max_features: int = 10_000,
    ngram_range: tuple[int, int] = (1, 2),
) -> tuple[np.ndarray, np.ndarray, TfidfVectorizer, LabelEncoder]:
    """
    Fit a TF-IDF vectorizer and LabelEncoder on the training corpus.
    Returns (X_sparse_matrix, y_encoded, fitted_vectorizer, fitted_encoder).
    """
    log.info(
        "Fitting TF-IDF vectorizer (max_features=%d, ngrams=%s)…",
        max_features,
        ngram_range,
    )
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        sublinear_tf=True,       # Apply log(1 + tf) scaling
        min_df=2,                # Ignore terms appearing in < 2 docs
        strip_accents="unicode",
        analyzer="word",
    )
    X = vectorizer.fit_transform(df["cleaned_text"]).toarray().astype(np.float32)

    encoder = LabelEncoder()
    y = encoder.fit_transform(df["sentiment_label"])

    log.info(
        "  → Feature matrix shape: %s | Classes: %s",
        X.shape,
        list(encoder.classes_),
    )
    return X, y, vectorizer, encoder


# =============================================================================
# SECTION 5 — Keras ANN Definition & Training
# =============================================================================

def build_ann(input_dim: int, num_classes: int) -> keras.Model:
    """
    Lightweight 3-layer Dense ANN for multi-class text sentiment:

    Architecture:
      Input  → Dense(256, ReLU) → BatchNorm → Dropout(0.4)
             → Dense(128, ReLU) → BatchNorm → Dropout(0.3)
             → Dense(64,  ReLU) → Dropout(0.2)
             → Dense(num_classes, Softmax)

    Design rationale:
      - BatchNormalization stabilizes training on sparse TF-IDF input.
      - Progressive Dropout (0.4 → 0.3 → 0.2) prevents over-fitting on
        heuristically labelled data.
      - Softmax output gives calibrated per-class probabilities used for
        the confidence score stored in sentiment_logs.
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


def train(
    X: np.ndarray,
    y: np.ndarray,
    num_classes: int,
    epochs: int = 30,
    batch_size: int = 64,
    validation_split: float = 0.15,
) -> tuple[keras.Model, dict]:
    """
    Split data, train the ANN, and return the trained model + history dict.

    Callbacks:
      - EarlyStopping: stops training when val_loss stops improving for 5
        consecutive epochs, then restores the best weights automatically.
      - ReduceLROnPlateau: halves the learning rate when val_loss stagnates
        for 3 epochs, allowing finer convergence.
    """
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=validation_split, random_state=42, stratify=y
    )
    log.info(
        "Train size: %d | Validation size: %d", len(X_train), len(X_val)
    )

    model = build_ann(input_dim=X_train.shape[1], num_classes=num_classes)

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

    log.info("Starting ANN training (max %d epochs, batch=%d)…", epochs, batch_size)
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stop, reduce_lr],
        verbose=1,
    )

    # Final evaluation on validation set
    val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
    log.info(
        "Training complete — val_loss: %.4f | val_accuracy: %.4f",
        val_loss,
        val_acc,
    )
    return model, history.history


# =============================================================================
# SECTION 6 — Artifact Persistence
# =============================================================================

def save_artifacts(
    model: keras.Model,
    vectorizer: TfidfVectorizer,
    encoder: LabelEncoder,
) -> None:
    """Save the trained model and scikit-learn artifacts to models/."""
    models_dir = ANN_MODEL_PATH.parent
    models_dir.mkdir(parents=True, exist_ok=True)

    log.info("Saving Keras model → %s", ANN_MODEL_PATH)
    model.save(str(ANN_MODEL_PATH))

    log.info("Saving TF-IDF vectorizer → %s", TFIDF_VECTORIZER_PATH)
    joblib.dump(vectorizer, str(TFIDF_VECTORIZER_PATH))

    log.info("Saving LabelEncoder → %s", LABEL_ENCODER_PATH)
    joblib.dump(encoder, str(LABEL_ENCODER_PATH))

    log.info("All artifacts saved successfully.")


# =============================================================================
# SECTION 7 — Entry Point
# =============================================================================

def main() -> None:
    log.info("=" * 60)
    log.info("SentiPulse — ANN Training Pipeline")
    log.info("=" * 60)

    # Step 1: Scrape
    df = scrape_reddit(REDDIT_SUBREDDITS, REDDIT_POST_LIMIT)
    if len(df) < 50:
        sys.exit(
            f"Only {len(df)} records scraped — not enough to train a reliable model. "
            "Increase REDDIT_POST_LIMIT or add more subreddits in .env."
        )

    # Step 2: Preprocess
    df = preprocess_dataframe(df)

    # Step 3: Auto-label
    df = label_dataframe(df)

    # Guard: ensure at least 2 classes exist for meaningful training
    unique_labels = df["sentiment_label"].nunique()
    if unique_labels < 2:
        sys.exit(
            "All scraped texts received the same label — dataset lacks diversity. "
            "Try different subreddits or lower VADER thresholds."
        )

    # Step 4: Vectorize
    X, y, vectorizer, encoder = build_features(df)

    # Step 5: Train
    num_classes = len(encoder.classes_)
    model, _history = train(X, y, num_classes=num_classes)

    # Step 6: Save
    save_artifacts(model, vectorizer, encoder)

    log.info("=" * 60)
    log.info("Training complete. Artifacts are ready in models/")
    log.info("Next step: run scripts/verify_model.py to sanity-check predictions.")
    log.info("=" * 60)


if __name__ == "__main__":
    main()
