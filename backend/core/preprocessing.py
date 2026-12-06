"""
backend/core/preprocessing.py
=============================
Shared, deterministic text cleaning for SentiPulse.
Used identically at training time (scripts/train_ann.py) and inference time
(backend/core/analyzer.py).

No external downloads or NLTK dependencies — safe for read-only serverless
environments.
"""
from __future__ import annotations

import re

# Standard English stopwords EXCLUDING negations and polarity-relevant words:
# kept words: not, no, nor, never, none, nothing, without, very, too, but,
#             however, against, more, most, less, only
STOP_WORDS: frozenset[str] = frozenset(
    {
        "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you",
        "your", "yours", "yourself", "yourselves", "he", "him", "his",
        "himself", "she", "her", "hers", "herself", "it", "its", "itself",
        "they", "them", "their", "theirs", "themselves", "what", "which",
        "who", "whom", "this", "that", "these", "those", "am", "is", "are",
        "was", "were", "be", "been", "being", "have", "has", "had", "having",
        "do", "does", "did", "doing", "a", "an", "the", "and", "if", "or",
        "because", "as", "until", "while", "of", "at", "by", "for", "with",
        "about", "between", "into", "through", "during", "before", "after",
        "above", "below", "to", "from", "up", "down", "in", "out", "on",
        "off", "over", "under", "again", "further", "then", "once", "here",
        "there", "when", "where", "why", "how", "all", "any", "both", "each",
        "few", "other", "some", "such", "own", "same", "so", "than", "s", "t",
        "can", "will", "just", "should", "now", "d", "ll", "m", "o", "re",
        "ve", "y", "ain", "aren", "couldn", "didn", "doesn", "hadn", "hasn",
        "haven", "isn", "ma", "mightn", "mustn", "needn", "shan", "shouldn",
        "wasn", "weren", "won", "wouldn",
    }
)

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_HTML_RE = re.compile(r"<[^>]+>")
_MENTION_RE = re.compile(r"@\w+")
_REDDIT_REF_RE = re.compile(r"\b[ru]/\w+")
_DONT_RE = re.compile(r"\bdon't\b")
_CANT_RE = re.compile(r"\bcan't\b")
_WONT_RE = re.compile(r"\bwon't\b")
_GENERIC_NT_RE = re.compile(r"\b([a-z]+)n't\b")
_NON_ALPHA_RE = re.compile(r"[^a-z\s]")
_WHITESPACE_RE = re.compile(r"\s{2,}")


def clean_text(text: str) -> str:
    """
    Normalize raw text for TF-IDF vectorization while preserving negations
    and polarity modifiers.

    Steps:
      1. Lowercase & normalize apostrophes
      2. Expand contractions before stripping punctuation
      3. Strip URLs, HTML tags, @mentions, and r/ or u/ references
      4. Keep ASCII letters only
      5. Drop stopwords (except negations/modifiers) and tokens < 2 chars
    """
    if not text or not text.strip():
        return ""

    text = text.lower().replace("\u2019", "'")

    # Expand contractions before punctuation removal
    text = _DONT_RE.sub("do not", text)
    text = _CANT_RE.sub("can not", text)
    text = _WONT_RE.sub("will not", text)
    text = _GENERIC_NT_RE.sub(r"\1 not", text)

    # Strip noise
    text = _URL_RE.sub(" ", text)
    text = _HTML_RE.sub(" ", text)
    text = _MENTION_RE.sub(" ", text)
    text = _REDDIT_REF_RE.sub(" ", text)

    # Letters only & collapse whitespace
    text = _NON_ALPHA_RE.sub(" ", text)
    text = _WHITESPACE_RE.sub(" ", text).strip()

    tokens = [t for t in text.split() if t not in STOP_WORDS and len(t) > 1]
    return " ".join(tokens)


if __name__ == "__main__":
    t1 = clean_text("This is not good").split()
    assert "not" in t1, f"Expected 'not' in {t1}"

    t2 = clean_text("I don't love it").split()
    assert "not" in t2 and "love" in t2, f"Expected 'not' and 'love' in {t2}"

    assert clean_text("") == "", "Expected empty string for empty input"
    print("preprocessing self-test passed")
