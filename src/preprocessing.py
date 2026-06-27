\
"""Text preprocessing utilities for the Persona 5 Royal sentiment project.

Pipeline:
1. Case folding
2. Cleaning URL, punctuation, digits, and special characters
3. Tokenization
4. Stopword removal
5. Stemming using Porter Stemmer
"""

from __future__ import annotations

import re
import string
from typing import List

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

try:
    from nltk.stem import PorterStemmer
except Exception:  # pragma: no cover
    PorterStemmer = None


CUSTOM_STOPWORDS = {
    "game", "games", "persona", "royal", "p5r", "steam", "play", "played",
    "playing", "really", "just", "like", "lot", "lots", "thing", "things",
    "get", "got", "make", "made", "time", "hours", "hour", "people", "also"
}

STOPWORDS = set(ENGLISH_STOP_WORDS).union(CUSTOM_STOPWORDS)

_stemmer = PorterStemmer() if PorterStemmer is not None else None


def case_folding(text: str) -> str:
    """Convert text to lowercase."""
    return str(text).lower()


def clean_text(text: str) -> str:
    """Remove URLs, HTML tags, punctuation, numbers, and special characters."""
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: str) -> List[str]:
    """Tokenize by whitespace after cleaning."""
    return text.split()


def remove_stopwords(tokens: List[str]) -> List[str]:
    """Remove English and project-specific stopwords."""
    return [token for token in tokens if token not in STOPWORDS and len(token) > 2]


def stem_tokens(tokens: List[str]) -> List[str]:
    """Stem tokens using Porter Stemmer. If NLTK is unavailable, return tokens as-is."""
    if _stemmer is None:
        return tokens
    return [_stemmer.stem(token) for token in tokens]


def preprocess_text(text: str) -> str:
    """Run full preprocessing pipeline and return a clean string."""
    folded = case_folding(text)
    cleaned = clean_text(folded)
    tokens = tokenize(cleaned)
    tokens = remove_stopwords(tokens)
    tokens = stem_tokens(tokens)
    return " ".join(tokens)


def preprocessing_steps(text: str) -> dict:
    """Return every preprocessing step for reporting/example display."""
    folded = case_folding(text)
    cleaned = clean_text(folded)
    tokens = tokenize(cleaned)
    no_stopwords = remove_stopwords(tokens)
    stemmed = stem_tokens(no_stopwords)
    return {
        "original_text": str(text),
        "case_folding": folded,
        "cleaning_text": cleaned,
        "tokenization": tokens,
        "stopword_removal": no_stopwords,
        "stemming": stemmed,
        "final_text": " ".join(stemmed),
    }
