"""TF-IDF feature extraction configuration and exploratory word-frequency helpers."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer


@dataclass
class TfidfConfig:
    """Configuration for TF-IDF vectorization inside the ML pipeline."""

    max_features: int = 5000
    ngram_range: Tuple[int, int] = (1, 2)
    min_df: int = 2
    max_df: float = 0.95
    sublinear_tf: bool = True

    def to_dict(self) -> Dict[str, Any]:
        """Serialize configuration as JSON-friendly dictionary."""
        data = asdict(self)
        data["ngram_range"] = list(self.ngram_range)
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TfidfConfig":
        """Reconstruct `TfidfConfig` from dictionary metadata."""
        parsed = dict(data)
        if "ngram_range" in parsed:
            parsed["ngram_range"] = tuple(parsed["ngram_range"])
        valid = {f: parsed[f] for f in cls.__dataclass_fields__ if f in parsed}
        return cls(**valid)


def build_tfidf_vectorizer(
    config: Optional[TfidfConfig] = None,
    n_train_samples: Optional[int] = None,
) -> TfidfVectorizer:
    """Create an unfitted `TfidfVectorizer` configured for leak-free pipelines.

    Note
    ----
    The vectorizer MUST only be fitted on training data (`X_train`) via
    `Pipeline.fit(X_train, y_train)` so test-set vocabulary and IDF weights
    never leak into training.
    """
    cfg = config or TfidfConfig()
    effective_min_df = cfg.min_df
    effective_max_df = cfg.max_df

    # Guard against tiny custom datasets where min_df=2 could prune everything
    if n_train_samples is not None and n_train_samples < 30:
        effective_min_df = 1
        effective_max_df = 1.0

    return TfidfVectorizer(
        max_features=cfg.max_features,
        ngram_range=cfg.ngram_range,
        min_df=effective_min_df,
        max_df=effective_max_df,
        sublinear_tf=cfg.sublinear_tf,
        strip_accents="unicode",
    )


def get_top_word_frequencies(
    texts: Iterable[str],
    top_n: int = 20,
    ngram_range: Tuple[int, int] = (1, 1),
) -> pd.DataFrame:
    """Compute top occurring terms in a collection of preprocessed texts."""
    text_list = [str(t) for t in texts if isinstance(t, str) and t.strip()]
    if not text_list:
        return pd.DataFrame(columns=["Term", "Count"])

    vectorizer = CountVectorizer(ngram_range=ngram_range, max_features=5000)
    try:
        matrix = vectorizer.fit_transform(text_list)
    except ValueError:
        return pd.DataFrame(columns=["Term", "Count"])

    counts = np.asarray(matrix.sum(axis=0)).ravel()
    terms = vectorizer.get_feature_names_out()
    freq_df = (
        pd.DataFrame({"Term": terms, "Count": counts})
        .sort_values("Count", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    return freq_df
