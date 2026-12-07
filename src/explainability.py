"""Explainable AI helpers for linear TF-IDF sentiment models.

Extracts global influential n-grams and per-review token contributions from
Logistic Regression and Linear Support Vector Machine (LinearSVC) pipelines.

Important Note
--------------
Linear model coefficients measure statistical associations between TF-IDF
features and sentiment labels in the training data; they are NOT causal
explanations of human intent.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.preprocessing import PreprocessingConfig, clean_text


EXPLAINABILITY_DISCLAIMER = (
    "Feature importance scores reflect statistical associations learned from TF-IDF "
    "weights in the training corpus—not causal reasoning or deep semantic understanding."
)


def _extract_binary_positive_weights(pipeline: Pipeline) -> Tuple[np.ndarray, np.ndarray]:
    """Return `(feature_names, positive_direction_weights)` aligned to Positive vs Negative."""
    vectorizer = pipeline.named_steps["tfidf"]
    classifier = pipeline.named_steps["classifier"]
    feature_names = vectorizer.get_feature_names_out()
    classes = list(classifier.classes_)

    if not hasattr(classifier, "coef_"):
        raise ValueError(
            f"Classifier '{type(classifier).__name__}' does not expose linear feature coefficients."
        )

    coef = classifier.coef_

    if coef.shape[0] == 1:
        # Binary classifier: coef_[0] points toward classes[1]
        weights = coef[0].astype(float)
        if len(classes) == 2 and classes[0] == "Positive" and classes[1] != "Positive":
            weights = -weights
        return feature_names, weights

    # Multiclass case (e.g., Negative / Neutral / Positive)
    if "Positive" in classes and "Negative" in classes:
        pos_idx = classes.index("Positive")
        neg_idx = classes.index("Negative")
        weights = (coef[pos_idx] - coef[neg_idx]).astype(float)
    else:
        weights = coef[-1].astype(float)

    return feature_names, weights


def get_global_feature_importance(
    pipeline: Pipeline,
    top_n: int = 15,
) -> Dict[str, Any]:
    """Return top influential Positive and Negative terms for linear models.

    Supported models: Logistic Regression, Linear Support Vector Machine.
    For Multinomial Naive Bayes, returns log-probability ratio weights as an
    indicative reference and flags the model type clearly.
    """
    vectorizer = pipeline.named_steps["tfidf"]
    classifier = pipeline.named_steps["classifier"]
    feature_names = vectorizer.get_feature_names_out()
    classes = list(classifier.classes_)

    if hasattr(classifier, "coef_"):
        names, weights = _extract_binary_positive_weights(pipeline)
        method = f"Learned linear coefficients ({type(classifier).__name__})"
    elif hasattr(classifier, "feature_log_prob_") and "Positive" in classes and "Negative" in classes:
        pos_idx = classes.index("Positive")
        neg_idx = classes.index("Negative")
        names = feature_names
        weights = (
            classifier.feature_log_prob_[pos_idx] - classifier.feature_log_prob_[neg_idx]
        ).astype(float)
        method = "Log-probability ratio (MultinomialNB)"
    else:
        return {
            "supported": False,
            "reason": f"Model '{type(classifier).__name__}' does not support coefficient-based global explanations.",
            "positive_features": pd.DataFrame(),
            "negative_features": pd.DataFrame(),
            "disclaimer": EXPLAINABILITY_DISCLAIMER,
        }

    df = pd.DataFrame({"Term": names, "Weight": weights})
    pos_df = (
        df[df["Weight"] > 0]
        .sort_values("Weight", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    neg_df = (
        df[df["Weight"] < 0]
        .sort_values("Weight", ascending=True)
        .head(top_n)
        .reset_index(drop=True)
    )
    neg_df["Magnitude"] = neg_df["Weight"].abs()

    return {
        "supported": True,
        "method": method,
        "positive_features": pos_df,
        "negative_features": neg_df,
        "disclaimer": EXPLAINABILITY_DISCLAIMER,
    }


def explain_single_prediction(
    raw_text: str,
    model_bundle: Dict[str, Any],
    top_n: int = 10,
) -> Dict[str, Any]:
    """Compute per-feature TF-IDF * coefficient contributions for a single review."""
    pipeline: Pipeline = model_bundle["pipeline"]
    classifier = pipeline.named_steps["classifier"]

    if not hasattr(classifier, "coef_"):
        return {
            "supported": False,
            "reason": (
                f"{model_bundle.get('model_name', type(classifier).__name__)} does not provide "
                "linear coefficient contributions. Train or select Logistic Regression or Linear SVM."
            ),
            "contributions": pd.DataFrame(),
            "disclaimer": EXPLAINABILITY_DISCLAIMER,
        }

    prep_cfg = PreprocessingConfig.from_dict(model_bundle.get("preprocessing_config", {}))
    cleaned = clean_text(raw_text, prep_cfg)
    if not cleaned.strip():
        return {
            "supported": False,
            "reason": "No recognizable words remained after text preprocessing.",
            "contributions": pd.DataFrame(),
            "disclaimer": EXPLAINABILITY_DISCLAIMER,
        }

    vectorizer = pipeline.named_steps["tfidf"]
    tfidf_vec = vectorizer.transform([cleaned])
    feature_names, weights = _extract_binary_positive_weights(pipeline)

    nonzero_indices = tfidf_vec.nonzero()[1]
    if len(nonzero_indices) == 0:
        return {
            "supported": True,
            "cleaned_text": cleaned,
            "contributions": pd.DataFrame(columns=["Term", "TFIDF_Score", "Model_Weight", "Contribution", "Direction"]),
            "note": "None of the tokens in this review matched the trained TF-IDF vocabulary.",
            "disclaimer": EXPLAINABILITY_DISCLAIMER,
        }

    rows = []
    for idx in nonzero_indices:
        tfidf_val = float(tfidf_vec[0, idx])
        weight_val = float(weights[idx])
        contrib = tfidf_val * weight_val
        rows.append(
            {
                "Term": str(feature_names[idx]),
                "TFIDF_Score": round(tfidf_val, 4),
                "Model_Weight": round(weight_val, 4),
                "Contribution": round(contrib, 4),
                "Direction": "Positive" if contrib >= 0 else "Negative",
            }
        )

    contrib_df = pd.DataFrame(rows)
    contrib_df["Abs_Contribution"] = contrib_df["Contribution"].abs()
    contrib_df = (
        contrib_df.sort_values("Abs_Contribution", ascending=False)
        .head(top_n)
        .drop(columns=["Abs_Contribution"])
        .reset_index(drop=True)
    )

    return {
        "supported": True,
        "cleaned_text": cleaned,
        "contributions": contrib_df,
        "disclaimer": EXPLAINABILITY_DISCLAIMER,
    }
