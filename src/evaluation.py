"""Model evaluation metrics, confusion matrix helpers, and model comparison."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def evaluate_predictions(
    y_true: np.ndarray | pd.Series | List[str],
    y_pred: np.ndarray | List[str],
    labels: List[str],
) -> Dict[str, Any]:
    """Compute comprehensive classification metrics without fabricating values.

    Includes both Macro-averaged and Weighted-averaged Precision, Recall, and
    F1-score so imbalanced datasets are evaluated fairly.
    """
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)

    accuracy = float(accuracy_score(y_true_arr, y_pred_arr))
    precision_macro = float(
        precision_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)
    )
    recall_macro = float(
        recall_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)
    )
    f1_macro = float(
        f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)
    )

    precision_weighted = float(
        precision_score(y_true_arr, y_pred_arr, average="weighted", zero_division=0)
    )
    recall_weighted = float(
        recall_score(y_true_arr, y_pred_arr, average="weighted", zero_division=0)
    )
    f1_weighted = float(
        f1_score(y_true_arr, y_pred_arr, average="weighted", zero_division=0)
    )

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=labels)
    report_dict = classification_report(
        y_true_arr,
        y_pred_arr,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )

    return {
        "accuracy": round(accuracy, 4),
        "precision": round(precision_macro, 4),
        "recall": round(recall_macro, 4),
        "f1_score": round(f1_macro, 4),
        "precision_weighted": round(precision_weighted, 4),
        "recall_weighted": round(recall_weighted, 4),
        "f1_weighted": round(f1_weighted, 4),
        "labels": list(labels),
        "confusion_matrix": cm.tolist(),
        "classification_report": report_dict,
    }


def build_comparison_dataframe(model_results: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
    """Create a ranked comparison table ordered by Test F1-score (macro)."""
    rows = []
    for model_name, result in model_results.items():
        metrics = result["metrics"]
        rows.append(
            {
                "Model": model_name,
                "Accuracy": metrics["accuracy"],
                "Precision (Macro)": metrics["precision"],
                "Recall (Macro)": metrics["recall"],
                "F1-Score (Macro)": metrics["f1_score"],
                "F1-Score (Weighted)": metrics["f1_weighted"],
                "Training Time (s)": round(result.get("training_time_sec", 0.0), 4),
            }
        )

    if not rows:
        return pd.DataFrame()

    df = (
        pd.DataFrame(rows)
        .sort_values(by=["F1-Score (Macro)", "Accuracy"], ascending=False)
        .reset_index(drop=True)
    )
    df["Rank"] = df.index + 1
    cols = ["Rank"] + [c for c in df.columns if c != "Rank"]
    return df[cols]


def select_best_model(model_results: Dict[str, Dict[str, Any]]) -> str:
    """Select the best model strictly based on highest Test F1-score (Macro).

    Using F1-score rather than raw Accuracy prevents selecting a model that
    merely predicts the majority class on imbalanced review datasets.
    """
    if not model_results:
        raise ValueError("No trained models available for selection.")

    best_name = max(
        model_results.keys(),
        key=lambda name: (
            model_results[name]["metrics"]["f1_score"],
            model_results[name]["metrics"]["accuracy"],
        ),
    )
    return best_name


def classification_report_to_df(report_dict: Dict[str, Any]) -> pd.DataFrame:
    """Convert `sklearn.metrics.classification_report(output_dict=True)` to DataFrame."""
    rows = []
    for key, val in report_dict.items():
        if isinstance(val, dict):
            rows.append(
                {
                    "Class / Average": key,
                    "Precision": round(val.get("precision", 0.0), 4),
                    "Recall": round(val.get("recall", 0.0), 4),
                    "F1-Score": round(val.get("f1-score", 0.0), 4),
                    "Support": int(val.get("support", 0)),
                }
            )
    return pd.DataFrame(rows)
