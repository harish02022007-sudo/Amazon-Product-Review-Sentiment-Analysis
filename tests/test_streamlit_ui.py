"""Automated Streamlit UI tests across all 9 pages using AppTest."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.data_loader import ColumnMapping, load_csv_file, prepare_dataset
from src.feature_extraction import TfidfConfig
from src.model_training import train_and_compare_models
from src.preprocessing import PreprocessingConfig


ROOT = Path(__file__).resolve().parent.parent
SAMPLE_CSV = ROOT / "data" / "sample_amazon_reviews.csv"


def _prepare_session_state():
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
    cleaned_df, report = prepare_dataset(raw_df, mapping, exclude_neutral=True, deduplicate_reviews=True)
    training_output = train_and_compare_models(
        cleaned_df,
        preprocessing_config=PreprocessingConfig(),
        tfidf_config=TfidfConfig(max_features=3000, ngram_range=(1, 2)),
        test_size=0.2,
        random_state=42,
    )
    best_name = training_output["best_model_name"]
    active_bundle = {
        "pipeline": training_output["model_results"][best_name]["pipeline"],
        "model_name": best_name,
        "model_version": "test-session",
        "preprocessing_config": training_output["preprocessing_config"],
        "metrics": training_output["model_results"][best_name]["metrics"],
    }
    return raw_df, cleaned_df, report, training_output, active_bundle


def test_home_dashboard_loads_sample_dataset():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20)
    at.run()
    assert not at.exception
    # Click "Load Sample Dataset"
    sample_btn = [b for b in at.button if "Load Sample Dataset" in b.label][0]
    sample_btn.click().run()
    assert not at.exception
    assert at.session_state["cleaned_df"] is not None
    assert len(at.session_state["cleaned_df"]) > 500


def test_all_subpages_render_without_exceptions():
    raw_df, cleaned_df, report, training_output, active_bundle = _prepare_session_state()

    pages = [
        "1_Dataset_Explorer.py",
        "2_Text_Preprocessing.py",
        "3_Model_Training.py",
        "4_Model_Comparison.py",
        "5_Live_Prediction.py",
        "6_Batch_Prediction.py",
        "7_Explainable_AI.py",
        "8_About_Project.py",
    ]

    for page_name in pages:
        at = AppTest.from_file(str(ROOT / "pages" / page_name), default_timeout=30)
        at.session_state["raw_df"] = raw_df
        at.session_state["dataset_name"] = "sample_amazon_reviews.csv"
        at.session_state["cleaned_df"] = cleaned_df
        at.session_state["cleaning_report"] = report
        at.session_state["prep_config"] = PreprocessingConfig()
        at.session_state["training_output"] = training_output
        at.session_state["active_model_bundle"] = active_bundle
        at.run()
        assert not at.exception, f"Page {page_name} raised exception: {at.exception}"

        # Interactive action checks on key pages
        if page_name == "5_Live_Prediction.py":
            analyze_btn = [b for b in at.button if "Analyze Sentiment" in b.label][0]
            analyze_btn.click().run()
            assert not at.exception
            assert at.session_state["last_live_result"]["predicted_sentiment"] == "Positive"

        if page_name == "7_Explainable_AI.py":
            explain_btn = [b for b in at.button if "Explain Review Prediction" in b.label][0]
            explain_btn.click().run()
            assert not at.exception

