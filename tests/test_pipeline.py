"""End-to-end automated test suite for Amazon Review Intelligence."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import pytest

from src.data_loader import (
    ColumnMapping,
    compute_dataset_summary,
    detect_column_suggestions,
    load_csv_file,
    prepare_dataset,
    validate_sentiment_column,
)
from src.explainability import explain_single_prediction, get_global_feature_importance
from src.feature_extraction import TfidfConfig
from src.model_training import (
    load_model_bundle,
    load_model_history,
    save_model_bundle,
    train_and_compare_models,
)
from src.prediction import predict_batch_reviews, predict_single_review
from src.preprocessing import PreprocessingConfig, clean_text


SAMPLE_CSV = Path(__file__).resolve().parent.parent / "data" / "sample_amazon_reviews.csv"


def test_csv_loading_and_column_detection():
    df = load_csv_file(SAMPLE_CSV)
    assert len(df) > 100
    suggestions = detect_column_suggestions(df)
    assert suggestions["review_text"] == "Review_Text"
    assert suggestions["rating"] == "Rating"
    assert suggestions["product_category"] == "Product_Category"
    assert suggestions["date"] == "Date"

    with pytest.raises(ValueError):
        load_csv_file(io.BytesIO(b"   "))


def test_dataset_cleaning_and_rating_mapping():
    raw = pd.DataFrame(
        {
            "body": ["Great item!", None, "   ", "Great item!", "Terrible item", "Average item", "Bad rating"],
            "stars": [5, 5, 4, 5, 1, 3, 9],
        }
    )
    mapping = ColumnMapping(review_text="body", rating="stars")
    cleaned, report = prepare_dataset(raw, mapping, exclude_neutral=True, deduplicate_reviews=True)

    assert report.missing_text_removed == 1
    assert report.empty_text_removed == 1
    assert report.duplicates_removed == 1
    assert report.invalid_ratings_removed == 1
    assert report.neutral_excluded == 1
    assert report.final_rows == 2
    assert set(cleaned["Sentiment"]) == {"Positive", "Negative"}
    assert "Product_Category" in cleaned.columns
    assert "Date" in cleaned.columns


def test_existing_sentiment_validation():
    valid_series = pd.Series(["Positive", "neg", "POSITIVE", "Negative", "Neutral"])
    ok, info = validate_sentiment_column(valid_series)
    assert ok is True
    assert set(info["valid_classes"]) == {"Negative", "Neutral", "Positive"}

    bad_series = pd.Series(["foo", "bar", "baz", "qux"])
    ok_bad, _ = validate_sentiment_column(bad_series)
    assert ok_bad is False


def test_preprocessing_preserves_negations_and_cleans_noise():
    cfg = PreprocessingConfig(
        lowercase=True,
        remove_html=True,
        remove_urls=True,
        expand_contractions=True,
        remove_special_chars=True,
        remove_stopwords=True,
        preserve_negations=True,
        normalization_method="lemmatize",
    )
    raw = "<b>Update:</b> I didn't love it! Not bad, see https://example.com/123"
    cleaned = clean_text(raw, cfg)
    assert "not" in cleaned.split()
    assert "http" not in cleaned
    assert "<b>" not in cleaned


def test_training_evaluation_persistence_and_prediction(tmp_path: Path):
    raw_df = load_csv_file(SAMPLE_CSV)
    mapping = ColumnMapping(
        review_text="Review_Text",
        rating="Rating",
        review_header="Review_Header",
        product_name="Product_Name",
        product_category="Product_Category",
        date="Date",
        unique_id="Unique_ID",
        combine_header_and_text=True,
    )
    cleaned_df, _ = prepare_dataset(raw_df, mapping, exclude_neutral=True, deduplicate_reviews=True)
    summary = compute_dataset_summary(cleaned_df)
    assert summary["total_reviews"] == len(cleaned_df)
    assert summary["neutral_reviews"] == 0

    output = train_and_compare_models(
        df=cleaned_df,
        preprocessing_config=PreprocessingConfig(),
        tfidf_config=TfidfConfig(max_features=3000, ngram_range=(1, 2)),
        test_size=0.2,
        random_state=42,
    )

    assert len(output["model_results"]) == 3
    assert output["split_info"]["stratified"] is True
    best_name = output["best_model_name"]
    assert output["comparison_df"].iloc[0]["Model"] == best_name

    # Save & load via Joblib
    saved_path = save_model_bundle(output, model_name=best_name, models_dir=tmp_path, version_tag="test-v1")
    assert saved_path.exists()
    history = load_model_history(tmp_path)
    assert len(history) == 1
    assert history[0]["model_version"] == "test-v1"

    loaded_bundle = load_model_bundle(saved_path)

    # Conditional probability check: LR vs LinearSVC
    lr_bundle = {
        "pipeline": output["model_results"]["Logistic Regression"]["pipeline"],
        "model_name": "Logistic Regression",
        "preprocessing_config": output["preprocessing_config"],
    }
    lr_pred = predict_single_review("I absolutely love this product. Excellent quality!", lr_bundle)
    assert lr_pred["predicted_sentiment"] == "Positive"
    assert lr_pred["has_probability"] is True
    assert 0.5 <= lr_pred["confidence"] <= 1.0

    svm_bundle = {
        "pipeline": output["model_results"]["Linear Support Vector Machine"]["pipeline"],
        "model_name": "Linear Support Vector Machine",
        "preprocessing_config": output["preprocessing_config"],
    }
    svm_pred = predict_single_review("Terrible quality, broken and waste of money.", svm_bundle)
    assert svm_pred["predicted_sentiment"] == "Negative"
    assert svm_pred["has_probability"] is False
    assert svm_pred["confidence"] is None
    assert svm_pred["decision_margin"] is not None

    # Global & local explainability
    g_exp = get_global_feature_importance(lr_bundle["pipeline"], top_n=10)
    assert g_exp["supported"] is True
    assert not g_exp["positive_features"].empty
    assert not g_exp["negative_features"].empty

    l_exp = explain_single_prediction("Excellent quality and fast delivery", loaded_bundle)
    assert l_exp["supported"] is True

    # Batch prediction + CSV roundtrip
    batch_input = pd.DataFrame(
        {
            "Review_Text": [
                "Excellent build quality and works great.",
                "",
                "Terrible defective product, returning immediately.",
            ]
        }
    )
    batch_out, batch_sum = predict_batch_reviews(batch_input, "Review_Text", loaded_bundle)
    assert batch_sum["total_analyzed"] == 2
    assert batch_sum["skipped_invalid_rows"] == 1
    assert "Predicted_Sentiment" in batch_out.columns
    csv_text = batch_out.to_csv(index=False)
    assert "Predicted_Sentiment" in csv_text
