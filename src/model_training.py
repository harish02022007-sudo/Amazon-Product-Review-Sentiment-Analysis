"""Leak-free ML training pipeline, Joblib persistence, and evaluation history."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.evaluation import (
    build_comparison_dataframe,
    evaluate_predictions,
    select_best_model,
)
from src.feature_extraction import TfidfConfig, build_tfidf_vectorizer
from src.preprocessing import PreprocessingConfig, preprocess_texts


SUPPORTED_MODELS = [
    "Logistic Regression",
    "Multinomial Naive Bayes",
    "Linear Support Vector Machine",
]

DEFAULT_MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
HISTORY_FILENAME = "model_history.json"


def create_estimator(
    model_name: str,
    random_state: int = 42,
    class_weight: Optional[str] = "balanced",
) -> Any:
    """Instantiate an unfitted scikit-learn classifier by name."""
    if model_name == "Logistic Regression":
        return LogisticRegression(
            max_iter=1000,
            random_state=random_state,
            class_weight=class_weight,
            solver="lbfgs",
        )
    if model_name == "Multinomial Naive Bayes":
        return MultinomialNB(alpha=1.0)
    if model_name == "Linear Support Vector Machine":
        return LinearSVC(
            random_state=random_state,
            class_weight=class_weight,
            max_iter=3000,
            dual="auto",
        )
    raise ValueError(f"Unsupported model '{model_name}'. Choose from {SUPPORTED_MODELS}.")


def split_dataset_safely(
    texts: pd.Series | List[str],
    labels: pd.Series | List[str],
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[List[str], List[str], List[str], List[str], bool]:
    """Split text and labels into train and test sets before any vectorization.

    Uses stratified sampling whenever every class has enough samples (>= 2) to
    appear in both splits. Returns `(X_train, X_test, y_train, y_test, used_stratify)`.
    """
    x_list = list(texts)
    y_list = list(labels)

    if len(x_list) < 6:
        raise ValueError("At least 6 valid reviews are required for train/test splitting.")

    label_counts = pd.Series(y_list).value_counts()
    if len(label_counts) < 2:
        raise ValueError(
            "At least 2 distinct sentiment classes are required for classification training."
        )

    min_count = int(label_counts.min())
    n_test = int(round(len(x_list) * test_size))
    can_stratify = min_count >= 2 and n_test >= len(label_counts) and (len(x_list) - n_test) >= len(label_counts)

    X_train, X_test, y_train, y_test = train_test_split(
        x_list,
        y_list,
        test_size=test_size,
        random_state=random_state,
        stratify=y_list if can_stratify else None,
    )
    return list(X_train), list(X_test), list(y_train), list(y_test), can_stratify


def train_and_compare_models(
    df: pd.DataFrame,
    text_col: str = "Review_Text_Raw",
    target_col: str = "Sentiment",
    preprocessing_config: Optional[PreprocessingConfig] = None,
    tfidf_config: Optional[TfidfConfig] = None,
    test_size: float = 0.2,
    random_state: int = 42,
    class_weight: Optional[str] = "balanced",
    selected_models: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Preprocess, split without leakage, train multiple classifiers, and evaluate.

    Data Leakage Prevention
    -----------------------
    1. `train_test_split` runs BEFORE fitting TF-IDF.
    2. Each classifier is wrapped inside an `sklearn.pipeline.Pipeline` whose
       `TfidfVectorizer` is fitted exclusively on `X_train`.
    """
    if text_col not in df.columns or target_col not in df.columns:
        raise ValueError(f"Dataset must contain '{text_col}' and '{target_col}' columns.")

    prep_cfg = preprocessing_config or PreprocessingConfig()
    vec_cfg = tfidf_config or TfidfConfig()
    models_to_train = selected_models or SUPPORTED_MODELS

    cleaned_texts = preprocess_texts(df[text_col].astype(str), prep_cfg)
    valid_mask = [bool(t.strip()) for t in cleaned_texts]
    filtered_texts = [t for t, keep in zip(cleaned_texts, valid_mask) if keep]
    filtered_labels = df.loc[valid_mask, target_col].astype(str).tolist()

    X_train, X_test, y_train, y_test, used_stratify = split_dataset_safely(
        filtered_texts,
        filtered_labels,
        test_size=test_size,
        random_state=random_state,
    )

    labels_sorted = sorted(pd.unique(pd.Series(filtered_labels)).tolist())
    model_results: Dict[str, Dict[str, Any]] = {}

    for model_name in models_to_train:
        start = time.perf_counter()
        pipeline = Pipeline(
            steps=[
                ("tfidf", build_tfidf_vectorizer(vec_cfg, n_train_samples=len(X_train))),
                ("classifier", create_estimator(model_name, random_state=random_state, class_weight=class_weight)),
            ]
        )
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        elapsed = time.perf_counter() - start

        metrics = evaluate_predictions(y_test, y_pred, labels=labels_sorted)
        vocab_size = len(pipeline.named_steps["tfidf"].vocabulary_)

        model_results[model_name] = {
            "pipeline": pipeline,
            "metrics": metrics,
            "training_time_sec": elapsed,
            "vocabulary_size": vocab_size,
            "y_test": y_test,
            "y_pred": list(y_pred),
        }

    best_model_name = select_best_model(model_results)
    comparison_df = build_comparison_dataframe(model_results)

    return {
        "model_results": model_results,
        "best_model_name": best_model_name,
        "comparison_df": comparison_df,
        "split_info": {
            "total_usable_samples": len(filtered_texts),
            "train_samples": len(X_train),
            "test_samples": len(X_test),
            "test_size": test_size,
            "random_state": random_state,
            "stratified": used_stratify,
            "classes": labels_sorted,
            "train_distribution": pd.Series(y_train).value_counts().to_dict(),
            "test_distribution": pd.Series(y_test).value_counts().to_dict(),
        },
        "preprocessing_config": prep_cfg.to_dict(),
        "tfidf_config": vec_cfg.to_dict(),
        "class_weight": class_weight,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def save_model_bundle(
    training_output: Dict[str, Any],
    model_name: Optional[str] = None,
    models_dir: Path = DEFAULT_MODELS_DIR,
    version_tag: Optional[str] = None,
) -> Path:
    """Persist a trained pipeline, vectorizer, metadata, and update evaluation history."""
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    chosen_name = model_name or training_output["best_model_name"]
    if chosen_name not in training_output["model_results"]:
        raise ValueError(f"Model '{chosen_name}' not found in training results.")

    result = training_output["model_results"][chosen_name]
    pipeline: Pipeline = result["pipeline"]
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    version = version_tag or f"v1.0-{timestamp}"
    slug = chosen_name.lower().replace(" ", "_")

    artifact = {
        "pipeline": pipeline,
        "vectorizer": pipeline.named_steps["tfidf"],
        "classifier": pipeline.named_steps["classifier"],
        "model_name": chosen_name,
        "model_version": version,
        "trained_at": training_output["trained_at"],
        "classes": training_output["split_info"]["classes"],
        "preprocessing_config": training_output["preprocessing_config"],
        "tfidf_config": training_output["tfidf_config"],
        "split_info": training_output["split_info"],
        "metrics": result["metrics"],
        "vocabulary_size": result["vocabulary_size"],
        "training_time_sec": round(result["training_time_sec"], 4),
    }

    versioned_path = models_dir / f"{slug}_{timestamp}.joblib"
    latest_path = models_dir / "latest_best_model.joblib"

    joblib.dump(artifact, versioned_path)
    joblib.dump(artifact, latest_path)

    # Append to evaluation history JSON
    history_path = models_dir / HISTORY_FILENAME
    history = load_model_history(models_dir)
    history.append(
        {
            "model_version": version,
            "model_name": chosen_name,
            "trained_at": training_output["trained_at"],
            "artifact_file": versioned_path.name,
            "accuracy": result["metrics"]["accuracy"],
            "precision_macro": result["metrics"]["precision"],
            "recall_macro": result["metrics"]["recall"],
            "f1_macro": result["metrics"]["f1_score"],
            "f1_weighted": result["metrics"]["f1_weighted"],
            "train_samples": training_output["split_info"]["train_samples"],
            "test_samples": training_output["split_info"]["test_samples"],
            "vocabulary_size": result["vocabulary_size"],
            "tfidf_config": training_output["tfidf_config"],
            "preprocessing_config": training_output["preprocessing_config"],
        }
    )
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    return versioned_path


def load_model_bundle(artifact_path: str | Path) -> Dict[str, Any]:
    """Load a saved `.joblib` model bundle from disk and validate its structure."""
    path = Path(artifact_path)
    if not path.exists():
        raise FileNotFoundError(f"Model artifact not found: {path}")
    bundle = joblib.load(path)
    required_keys = {"pipeline", "model_name", "preprocessing_config"}
    missing = required_keys - set(bundle.keys())
    if missing:
        raise ValueError(f"Invalid model artifact; missing keys: {sorted(missing)}")
    return bundle


def list_saved_models(models_dir: Path = DEFAULT_MODELS_DIR) -> List[Path]:
    """List saved `.joblib` model artifacts sorted newest-first."""
    models_dir = Path(models_dir)
    if not models_dir.exists():
        return []
    files = [p for p in models_dir.glob("*.joblib") if p.name != "latest_best_model.joblib"]
    return sorted(files, key=lambda p: p.stat().st_mtime, reverse=True)


def load_model_history(models_dir: Path = DEFAULT_MODELS_DIR) -> List[Dict[str, Any]]:
    """Load model evaluation history records from `models/model_history.json`."""
    history_path = Path(models_dir) / HISTORY_FILENAME
    if not history_path.exists():
        return []
    try:
        data = json.loads(history_path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except json.JSONDecodeError:
        return []
