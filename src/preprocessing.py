"""Reusable NLP text preprocessing utilities with negation preservation.

Provides configurable text cleaning (lowercasing, HTML & URL stripping,
contraction expansion, special-character handling, negation-aware stopword
removal, and stemming or lemmatization) plus before/after inspection helpers.
"""

from __future__ import annotations

import html
import re
from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Any, Dict, Iterable, List, Literal, Set

import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer


# Negation & contrast tokens that strongly flip sentiment and should NOT be dropped
NEGATION_WORDS: Set[str] = {
    "no",
    "not",
    "nor",
    "never",
    "neither",
    "none",
    "nobody",
    "nothing",
    "nowhere",
    "hardly",
    "scarcely",
    "barely",
    "without",
    "cannot",
    "cant",
    "don",
    "dont",
    "doesn",
    "doesnt",
    "didn",
    "didnt",
    "won",
    "wont",
    "wouldn",
    "wouldnt",
    "shouldn",
    "shouldnt",
    "couldn",
    "couldnt",
    "isn",
    "isnt",
    "aren",
    "arent",
    "wasn",
    "wasnt",
    "weren",
    "werent",
    "hasn",
    "hasnt",
    "haven",
    "havent",
    "hadn",
    "hadnt",
    "mustn",
    "mustnt",
    "needn",
    "neednt",
    "but",
    "however",
    "although",
    "yet",
}

CONTRACTION_PATTERNS = [
    (re.compile(r"\bwon't\b", re.IGNORECASE), "will not"),
    (re.compile(r"\bcan't\b", re.IGNORECASE), "cannot"),
    (re.compile(r"\bshan't\b", re.IGNORECASE), "shall not"),
    (re.compile(r"n't\b", re.IGNORECASE), " not"),
    (re.compile(r"'re\b", re.IGNORECASE), " are"),
    (re.compile(r"'ve\b", re.IGNORECASE), " have"),
    (re.compile(r"'ll\b", re.IGNORECASE), " will"),
    (re.compile(r"'d\b", re.IGNORECASE), " would"),
    (re.compile(r"'m\b", re.IGNORECASE), " am"),
]

HTML_TAG_RE = re.compile(r"<[^>]+>")
URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
SPECIAL_CHAR_RE = re.compile(r"[^a-zA-Z\s]")
WHITESPACE_RE = re.compile(r"\s+")


@dataclass
class PreprocessingConfig:
    """Configuration controlling every step of text preprocessing."""

    lowercase: bool = True
    remove_html: bool = True
    remove_urls: bool = True
    expand_contractions: bool = True
    remove_special_chars: bool = True
    normalize_whitespace: bool = True
    remove_stopwords: bool = True
    preserve_negations: bool = True
    normalization_method: Literal["none", "lemmatize", "stem"] = "lemmatize"

    def to_dict(self) -> Dict[str, Any]:
        """Serialize configuration for metadata storage and UI state."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PreprocessingConfig":
        """Reconstruct configuration from saved metadata dictionary."""
        valid_fields = {f: data[f] for f in cls.__dataclass_fields__ if f in data}
        return cls(**valid_fields)


@lru_cache(maxsize=1)
def _get_nltk_stopwords() -> Set[str]:
    """Load English stopwords with automatic fallback if corpus is missing."""
    try:
        return set(stopwords.words("english"))
    except LookupError:
        try:
            nltk.download("stopwords", quiet=True)
            return set(stopwords.words("english"))
        except Exception:
            # Minimal fallback list if offline and corpus unavailable
            return {
                "a", "an", "the", "is", "are", "was", "were", "be", "been",
                "being", "in", "on", "at", "to", "for", "of", "with", "and",
                "or", "it", "its", "this", "that", "these", "those", "i", "me",
                "my", "we", "our", "you", "your", "he", "she", "they", "them",
            }


@lru_cache(maxsize=1)
def _get_lemmatizer() -> WordNetLemmatizer | None:
    """Load WordNetLemmatizer, falling back gracefully if offline/unavailable."""
    try:
        lemmatizer = WordNetLemmatizer()
        lemmatizer.lemmatize("testing")
        return lemmatizer
    except Exception:
        try:
            nltk.download("wordnet", quiet=True)
            nltk.download("omw-1.4", quiet=True)
            lemmatizer = WordNetLemmatizer()
            lemmatizer.lemmatize("testing")
            return lemmatizer
        except Exception:
            return None


@lru_cache(maxsize=1)
def _get_stemmer() -> PorterStemmer:
    return PorterStemmer()


def get_effective_stopwords(preserve_negations: bool = True) -> Set[str]:
    """Return stopword set, optionally keeping sentiment-critical negation words."""
    base = set(_get_nltk_stopwords())
    if preserve_negations:
        base = base - NEGATION_WORDS
    return base


def clean_text(text: Any, config: Optional[PreprocessingConfig] = None) -> str:
    """Clean and normalize a single review string using `config`."""
    if config is None:
        config = PreprocessingConfig()
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""

    value = html.unescape(str(text))

    if config.remove_html:
        value = HTML_TAG_RE.sub(" ", value)

    if config.remove_urls:
        value = URL_RE.sub(" ", value)

    if config.expand_contractions:
        for pattern, replacement in CONTRACTION_PATTERNS:
            value = pattern.sub(replacement, value)

    if config.lowercase:
        value = value.lower()

    if config.remove_special_chars:
        value = SPECIAL_CHAR_RE.sub(" ", value)

    if config.normalize_whitespace:
        value = WHITESPACE_RE.sub(" ", value).strip()

    if not value:
        return ""

    tokens = value.split()

    if config.remove_stopwords:
        stop_set = get_effective_stopwords(preserve_negations=config.preserve_negations)
        if config.lowercase:
            tokens = [tok for tok in tokens if tok not in stop_set]
        else:
            tokens = [tok for tok in tokens if tok.lower() not in stop_set]

    if config.normalization_method == "lemmatize":
        lemmatizer = _get_lemmatizer()
        if lemmatizer is not None:
            tokens = [lemmatizer.lemmatize(tok) for tok in tokens]
    elif config.normalization_method == "stem":
        stemmer = _get_stemmer()
        tokens = [stemmer.stem(tok) for tok in tokens]

    return " ".join(tokens)


def preprocess_texts(
    texts: Iterable[Any],
    config: Optional[PreprocessingConfig] = None,
) -> List[str]:
    """Apply `clean_text` across an iterable of review strings."""
    cfg = config or PreprocessingConfig()
    return [clean_text(t, cfg) for t in texts]


def get_preprocessing_examples(
    df: pd.DataFrame,
    text_col: str = "Review_Text_Raw",
    config: Optional[PreprocessingConfig] = None,
    n: int = 5,
) -> pd.DataFrame:
    """Return a DataFrame comparing original vs cleaned reviews for inspection."""
    cfg = config or PreprocessingConfig()
    if df.empty or text_col not in df.columns:
        return pd.DataFrame(columns=["Original_Review", "Cleaned_Review", "Original_Words", "Cleaned_Words"])

    sample = df.head(n).copy()
    originals = sample[text_col].astype(str).tolist()
    cleaned = [clean_text(text, cfg) for text in originals]

    rows = []
    for idx, (orig, cln) in enumerate(zip(originals, cleaned)):
        row_data = {
            "Original_Review": orig,
            "Cleaned_Review": cln,
            "Original_Words": len(orig.split()),
            "Cleaned_Words": len(cln.split()),
        }
        if "Sentiment" in sample.columns:
            row_data["Sentiment"] = sample.iloc[idx]["Sentiment"]
        rows.append(row_data)

    return pd.DataFrame(rows)
