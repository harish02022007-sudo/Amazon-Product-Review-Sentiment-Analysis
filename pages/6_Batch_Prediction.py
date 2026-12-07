"""Batch CSV Sentiment Analysis & Downloadable Predictions."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from src.data_loader import detect_column_suggestions, load_csv_file
from src.prediction import predict_batch_reviews
from src.ui_components import PALETTE, render_hero, render_kpi_card, render_sidebar, style_plotly_fig


st.set_page_config(page_title="Batch Prediction | Amazon Review Intelligence", page_icon="📦", layout="wide")
render_sidebar()

render_hero(
    "Batch Review Analysis",
    "Upload a CSV containing multiple product reviews, classify all valid rows in bulk, and download the annotated results.",
)

bundle = st.session_state.get("active_model_bundle")
if bundle is None:
    st.warning("No active trained model found. Train and save a model in **Model Training** first.")
    st.stop()

st.caption(f"Using active model: **{bundle['model_name']}** (`{bundle.get('model_version', 'session')}`)")

batch_file = st.file_uploader("Upload CSV for Batch Sentiment Prediction", type=["csv"], key="batch_uploader")

if batch_file is None:
    st.info("Upload any CSV file containing a review text column to run batch sentiment prediction.")
    st.stop()

try:
    batch_df = load_csv_file(batch_file)
except Exception as exc:
    st.error(f"Failed to read uploaded CSV: {exc}")
    st.stop()

suggestions = detect_column_suggestions(batch_df)
cols = list(batch_df.columns)
default_idx = cols.index(suggestions["review_text"]) if suggestions.get("review_text") in cols else 0

text_col = st.selectbox("Select Review Text Column", options=cols, index=default_idx)

if st.button("Run Batch Sentiment Analysis", type="primary"):
    with st.spinner("Preprocessing reviews and generating predictions..."):
        try:
            results_df, summary = predict_batch_reviews(batch_df, text_col, bundle)
            st.session_state["batch_results_df"] = results_df
            st.session_state["batch_summary"] = summary
        except Exception as exc:
            st.error(f"Batch prediction failed: {exc}")

results_df = st.session_state.get("batch_results_df")
summary = st.session_state.get("batch_summary")

if results_df is not None and summary is not None:
    st.divider()
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Reviews Analyzed", f"{summary['total_analyzed']:,}", f"Skipped invalid: {summary['skipped_invalid_rows']:,}")
    with k2:
        render_kpi_card("Positive Count", f"{summary['positive_count']:,}", f"{summary['positive_pct']:.1f}%")
    with k3:
        render_kpi_card("Negative Count", f"{summary['negative_count']:,}", f"{summary['negative_pct']:.1f}%")
    with k4:
        render_kpi_card("Positive %", f"{summary['positive_pct']:.1f}%", "Predicted Positive")
    with k5:
        render_kpi_card("Negative %", f"{summary['negative_pct']:.1f}%", "Predicted Negative")

    c_chart, c_dl = st.columns([1.4, 1])
    with c_chart:
        sent_counts = results_df["Predicted_Sentiment"].value_counts().reset_index()
        sent_counts.columns = ["Predicted Sentiment", "Count"]
        fig = px.pie(
            sent_counts,
            names="Predicted Sentiment",
            values="Count",
            hole=0.5,
            color="Predicted Sentiment",
            color_discrete_map={
                "Positive": PALETTE["positive"],
                "Negative": PALETTE["negative"],
                "Neutral": PALETTE["neutral"],
            },
        )
        st.plotly_chart(style_plotly_fig(fig, "Batch Prediction Breakdown", height=340), use_container_width=True)

    with c_dl:
        st.markdown("#### Export Annotated Results")
        st.write(
            f"Download all {len(results_df):,} analyzed reviews with `Cleaned_Review`, "
            "`Predicted_Sentiment`" + (", and `Confidence_Score`." if summary["has_probability"] else ".")
        )
        csv_bytes = results_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Predictions CSV",
            data=csv_bytes,
            file_name="amazon_review_sentiment_predictions.csv",
            mime="text/csv",
            type="primary",
            use_container_width=True,
        )

    st.subheader("Individual Prediction Results")
    st.dataframe(results_df.head(200), use_container_width=True, hide_index=True)
    if len(results_df) > 200:
        st.caption(f"Showing first 200 of {len(results_df):,} rows in table; full dataset is included in CSV download.")
