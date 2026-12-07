"""Live single-review and batch CSV sentiment prediction utilities."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.explainability import explain_single_prediction
from src.preprocessing import PreprocessingConfig, clean_text, preprocess_texts


EXAMPLE_REVIEWS: List[Dict[str, str]] = [
    {
        "label": "Strong Positive",
        "text": "I absolutely love this product. Excellent quality and fast delivery.",
    },
    {
        "label": "Strong Negative",
        "text": "Terrible quality and completely stopped working after two days. Waste of money, do not buy.",
    },
    {
        "label": "Negation Handling Test",
        "text": "Not bad at all, actually the battery life is not disappointing and works great.",
    },
    {
        "label": "Mixed / Critical Negative",
        "text": "Packaging looked nice, however the device overheats quickly and customer support never replied.",
    },
]


def predict_single_review(
    review_text: str,
    model_bundle: Dict[str, Any],
    top_n_words: int = 10,
) -> Dict[str, Any]:
    """Predict sentiment for a single review using the loaded model bundle.

    Only populates `confidence` and `probabilities` when the underlying
    classifier implements `predict_proba` (e.g., Logistic Regression,
    Multinomial Naive Bayes). For LinearSVC, reports `has_probability=False`
    alongside the raw decision margin instead of fabricating probabilities.
    """
    if not review_text or not str(review_text).strip():
        raise ValueError("Please enter a non-empty product review before predicting.")

    prep_cfg = PreprocessingConfig.from_dict(model_bundle.get("preprocessing_config", {}))
    cleaned = clean_text(review_text, prep_cfg)
    if not cleaned.strip():
        raise ValueError(
            "After preprocessing (removing punctuation/stopwords), no meaningful words remained. "
            "Please enter a review containing descriptive words."
        )

    pipeline: Pipeline = model_bundle["pipeline"]
    classifier = pipeline.named_steps["classifier"]
    classes = list(classifier.classes_)

    predicted_label = str(pipeline.predict([cleaned])[0])

    has_probability = hasattr(classifier, "predict_proba")
    confidence: Optional[float] = None
    probabilities: Dict[str, float] = {}
    decision_margin: Optional[float] = None

    if has_probability:
        proba_vec = pipeline.predict_proba([cleaned])[0]
        probabilities = {str(cls): round(float(prob), 4) for cls, prob in zip(classes, proba_vec)}
        confidence = round(float(np.max(proba_vec)), 4)
    elif hasattr(classifier, "decision_function"):
        raw_decision = pipeline.decision_function([cleaned])
        if np.ndim(raw_decision) == 1:
            decision_margin = round(float(raw_decision[0]), 4)
        else:
            decision_margin = round(float(np.max(raw_decision[0])), 4)

    explanation = explain_single_prediction(review_text, model_bundle, top_n=top_n_words)

    return {
        "raw_text": review_text,
        "cleaned_text": cleaned,
        "predicted_sentiment": predicted_label,
        "model_name": model_bundle.get("model_name", type(classifier).__name__),
        "model_version": model_bundle.get("model_version", "unknown"),
        "has_probability": has_probability,
        "confidence": confidence,
        "probabilities": probabilities,
        "decision_margin": decision_margin,
        "explanation": explanation,
    }


def predict_batch_reviews(
    df: pd.DataFrame,
    text_column: str,
    model_bundle: Dict[str, Any],
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Run sentiment prediction on all valid reviews in an uploaded DataFrame."""
    if text_column not in df.columns:
        raise ValueError(f"Column '{text_column}' was not found in the uploaded CSV.")

    prep_cfg = PreprocessingConfig.from_dict(model_bundle.get("preprocessing_config", {}))
    pipeline: Pipeline = model_bundle["pipeline"]
    classifier = pipeline.named_steps["classifier"]
    classes = list(classifier.classes_)
    has_probability = hasattr(classifier, "predict_proba")

    work = df.copy()
    raw_series = work[text_column].fillna("").astype(str).str.strip()
    cleaned_list = preprocess_texts(raw_series.tolist(), prep_cfg)

    valid_mask = pd.Series([bool(raw) and bool(cln.strip()) for raw, cln in zip(raw_series, cleaned_list)], index=work.index)
    skipped_rows = int((~valid_mask).sum())

    if int(valid_mask.sum()) == 0:
        raise ValueError("No valid non-empty reviews were found in the selected column.")

    valid_df = work.loc[valid_mask].copy().reset_index(drop=True)
    valid_cleaned = [cln for cln, keep in zip(cleaned_list, valid_mask) if keep]

    predictions = pipeline.predict(valid_cleaned)
    valid_df["Cleaned_Review"] = valid_cleaned
    valid_df["Predicted_Sentiment"] = [str(p) for p in predictions]

    if has_probability:
        proba_matrix = pipeline.predict_proba(valid_cleaned)
        valid_df["Confidence_Score"] = np.round(np.max(proba_matrix, axis=1), 4)
        for idx, cls in enumerate(classes):
            valid_df[f"Prob_{cls}"] = np.round(proba_matrix[:, idx], 4)

    counts = valid_df["Predicted_Sentiment"].value_counts().to_dict()
    total_analyzed = len(valid_df)
    pos_count = int(counts.get("Positive", 0))
    neg_count = int(counts.get("Negative", 0))
    neu_count = int(counts.get("Neutral", 0))

    summary = {
        "total_uploaded_rows": len(df),
        "skipped_invalid_rows": skipped_rows,
        "total_analyzed": total_analyzed,
        "positive_count": pos_count,
        "negative_count": neg_count,
        "neutral_count": neu_count,
        "positive_pct": round((pos_count / total_analyzed) * 100, 2) if total_analyzed else 0.0,
        "negative_pct": round((neg_count / total_analyzed) * 100, 2) if total_analyzed else 0.0,
        "has_probability": has_probability,
        "model_name": model_bundle.get("model_name", type(classifier).__name__),
        "model_version": model_bundle.get("model_version", "unknown"),
    }
    return valid_df, summary
