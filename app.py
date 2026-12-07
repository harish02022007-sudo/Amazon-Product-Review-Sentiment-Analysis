"""Home Dashboard for Amazon Review Intelligence."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from src.data_loader import (
    ColumnMapping,
    compute_dataset_summary,
    detect_column_suggestions,
    load_csv_file,
    prepare_dataset,
    validate_sentiment_column,
)
from src.ui_components import (
    PALETTE,
    load_sample_dataset_into_session,
    render_hero,
    render_kpi_card,
    render_sidebar,
    style_plotly_fig,
)


st.set_page_config(
    page_title="Amazon Review Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

render_sidebar()

render_hero(
    "Amazon Review Intelligence",
    "AI-Powered Product Review Sentiment Analyzer — Upload any Amazon review CSV, explore trends, train leak-free NLP models, and inspect explainable predictions.",
)

# ------------------------------------------------------------------
# 1. Dataset Upload & Sample Loader
# ------------------------------------------------------------------
col_upload, col_sample = st.columns([3, 1], vertical_alignment="bottom")

with col_upload:
    uploaded_file = st.file_uploader(
        "Upload Amazon Product Review CSV Dataset",
        type=["csv"],
        help="Supports any CSV containing review text and star ratings (or an existing sentiment column).",
    )

with col_sample:
    if st.button("Load Sample Dataset", use_container_width=True, type="secondary"):
        if load_sample_dataset_into_session():
            st.toast("Loaded bundled sample Amazon review dataset (1,105 raw rows).", icon="✅")
        else:
            st.error("Bundled sample dataset not found in `data/sample_amazon_reviews.csv`.")

if uploaded_file is not None:
    file_sig = f"{uploaded_file.name}:{uploaded_file.size}"
    if st.session_state.get("uploaded_file_sig") != file_sig:
        try:
            raw_df = load_csv_file(uploaded_file)
            st.session_state["raw_df"] = raw_df
            st.session_state["dataset_name"] = uploaded_file.name
            st.session_state["uploaded_file_sig"] = file_sig
            st.session_state["cleaned_df"] = None
            st.session_state["cleaning_report"] = None
            st.success(f"Loaded `{uploaded_file.name}` ({len(raw_df):,} rows, {len(raw_df.columns)} columns).")
        except Exception as exc:
            st.error(f"Could not read CSV file: {exc}")

raw_df = st.session_state.get("raw_df")

if raw_df is None:
    st.info(
        "Upload a CSV file above or click **Load Sample Dataset** to inspect the data, "
        "train ML models, and generate live sentiment predictions."
    )
    st.markdown(
        """
        <div class="ari-card">
            <h4 style="margin-top:0;">Workflow Overview</h4>
            <ol style="margin-bottom:0;">
                <li><strong>Home Dashboard:</strong> Upload your CSV, map columns, and clean missing/duplicate/invalid rows.</li>
                <li><strong>Dataset Explorer:</strong> Filter reviews and inspect real sentiment, category, rating, trend, and word-cloud analytics.</li>
                <li><strong>Text Preprocessing:</strong> Configure negation-preserving NLP cleaning and inspect before/after examples.</li>
                <li><strong>Model Training & Comparison:</strong> Train Logistic Regression, Multinomial Naive Bayes, and Linear SVM without test-set leakage.</li>
                <li><strong>Live, Batch & Explainable AI:</strong> Predict single or bulk CSV reviews and inspect learned feature weights.</li>
            </ol>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()

# ------------------------------------------------------------------
# 2. Flexible Column Mapping & Cleaning Configuration
# ------------------------------------------------------------------
with st.expander("Dataset Schema Mapping & Cleaning Options", expanded=(st.session_state.get("cleaned_df") is None)):
    suggestions = detect_column_suggestions(raw_df)
    all_cols = list(raw_df.columns)
    optional_cols = ["(None)"] + all_cols

    def _default_idx(col_list, candidate, fallback=0):
        if candidate and candidate in col_list:
            return col_list.index(candidate)
        return fallback

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        text_col = st.selectbox(
            "Review Text Column *",
            options=all_cols,
            index=_default_idx(all_cols, suggestions.get("review_text")),
        )
        header_col = st.selectbox(
            "Review Header Column (Optional)",
            options=optional_cols,
            index=_default_idx(optional_cols, suggestions.get("review_header")),
        )
    with c2:
        label_source = st.radio(
            "Sentiment Target Source",
            options=["Derive from Star Rating (1–5)", "Use Existing Sentiment Column"],
            index=0 if not st.session_state.get("use_existing_sentiment") else 1,
        )
        use_existing = label_source == "Use Existing Sentiment Column"
    with c3:
        rating_col = st.selectbox(
            "Rating Column" + (" *" if not use_existing else " (Optional)"),
            options=optional_cols,
            index=_default_idx(optional_cols, suggestions.get("rating")),
        )
        sentiment_col = st.selectbox(
            "Existing Sentiment Column" + (" *" if use_existing else " (Optional)"),
            options=optional_cols,
            index=_default_idx(optional_cols, suggestions.get("sentiment_label")),
        )
    with c4:
        category_col = st.selectbox(
            "Product Category (Optional)",
            options=optional_cols,
            index=_default_idx(optional_cols, suggestions.get("product_category")),
        )
        date_col = st.selectbox(
            "Date Column (Optional)",
            options=optional_cols,
            index=_default_idx(optional_cols, suggestions.get("date")),
        )

    c5, c6, c7, c8 = st.columns(4)
    with c5:
        product_col = st.selectbox(
            "Product Name (Optional)",
            options=optional_cols,
            index=_default_idx(optional_cols, suggestions.get("product_name")),
        )
    with c6:
        id_col = st.selectbox(
            "Unique ID (Optional)",
            options=optional_cols,
            index=_default_idx(optional_cols, suggestions.get("unique_id")),
        )
    with c7:
        exclude_neutral = st.checkbox(
            "Exclude Neutral (Rating = 3) for binary classification",
            value=st.session_state.get("exclude_neutral", True),
        )
        combine_header = st.checkbox(
            "Combine Review Header + Review Text",
            value=True,
            disabled=(header_col == "(None)"),
        )
    with c8:
        deduplicate = st.checkbox(
            "Remove duplicate review texts (prevents leakage)",
            value=True,
        )

    if use_existing and sentiment_col != "(None)":
        is_valid, details = validate_sentiment_column(raw_df[sentiment_col])
        if is_valid:
            st.success(
                f"Validated `{sentiment_col}`: classes={details['valid_classes']} "
                f"({details['valid_ratio']*100:.1f}% valid rows)."
            )
        else:
            st.error(f"Invalid sentiment column: {details.get('reason', '')} Sample invalid: {details.get('invalid_values', [])}")

    if st.button("Apply Column Mapping & Clean Dataset", type="primary"):
        try:
            mapping = ColumnMapping(
                review_text=text_col,
                rating=None if rating_col == "(None)" else rating_col,
                review_header=None if header_col == "(None)" else header_col,
                sentiment_label=None if sentiment_col == "(None)" else sentiment_col,
                product_name=None if product_col == "(None)" else product_col,
                product_category=None if category_col == "(None)" else category_col,
                date=None if date_col == "(None)" else date_col,
                unique_id=None if id_col == "(None)" else id_col,
                combine_header_and_text=(combine_header and header_col != "(None)"),
            )
            cleaned_df, report = prepare_dataset(
                raw_df,
                mapping=mapping,
                use_existing_sentiment=use_existing,
                exclude_neutral=exclude_neutral,
                deduplicate_reviews=deduplicate,
            )
            st.session_state["column_mapping"] = mapping
            st.session_state["use_existing_sentiment"] = use_existing
            st.session_state["exclude_neutral"] = exclude_neutral
            st.session_state["cleaned_df"] = cleaned_df
            st.session_state["cleaning_report"] = report
            st.success(f"Dataset cleaned successfully! {len(cleaned_df):,} valid reviews ready.")
        except Exception as exc:
            st.error(f"Dataset preparation failed: {exc}")

cleaned_df = st.session_state.get("cleaned_df")
report = st.session_state.get("cleaning_report")

if cleaned_df is None:
    st.warning("Configure column mapping above and click **Apply Column Mapping & Clean Dataset**.")
    st.stop()

# ------------------------------------------------------------------
# 3. Cleaning Audit & Real Overview KPIs
# ------------------------------------------------------------------
if report is not None:
    with st.expander("Data Cleaning Audit Trail", expanded=False):
        r_dict = report.to_dict()
        a1, a2, a3, a4, a5, a6 = st.columns(6)
        a1.metric("Raw Rows", f"{r_dict['raw_rows']:,}")
        a2.metric("Missing/Empty Removed", f"{r_dict['missing_text_removed'] + r_dict['empty_text_removed']:,}")
        a3.metric("Duplicates Removed", f"{r_dict['duplicates_removed']:,}")
        a4.metric("Invalid Ratings/Labels", f"{r_dict['invalid_ratings_removed'] + r_dict['invalid_sentiment_labels_removed']:,}")
        a5.metric("Neutral Excluded", f"{r_dict['neutral_excluded']:,}")
        a6.metric("Final Clean Rows", f"{r_dict['final_rows']:,}")
        for w in r_dict["warnings"]:
            st.warning(w)

summary = compute_dataset_summary(cleaned_df)

k1, k2, k3, k4, k5 = st.columns(5)
with k1:
    render_kpi_card("Total Clean Reviews", f"{summary['total_reviews']:,}", f"Source: {st.session_state.get('dataset_name', 'CSV')}")
with k2:
    render_kpi_card("Positive Reviews", f"{summary['positive_reviews']:,}", f"{summary['positive_pct']:.1f}% of dataset")
with k3:
    render_kpi_card("Negative Reviews", f"{summary['negative_reviews']:,}", f"{summary['negative_pct']:.1f}% of dataset")
with k4:
    if summary["neutral_reviews"] > 0:
        render_kpi_card("Neutral Reviews", f"{summary['neutral_reviews']:,}", f"{summary['neutral_pct']:.1f}% of dataset")
    else:
        render_kpi_card("Neutral Reviews", "0", "Excluded (Binary Mode)")
with k5:
    avg_str = f"{summary['average_rating']:.2f} / 5.0" if summary["average_rating"] is not None else "N/A"
    render_kpi_card("Average Rating", avg_str, "Actual dataset mean")

# ------------------------------------------------------------------
# 4. Overview Visualizations (Real Data Only)
# ------------------------------------------------------------------
ch1, ch2 = st.columns(2)

with ch1:
    sent_counts = cleaned_df["Sentiment"].value_counts().reset_index()
    sent_counts.columns = ["Sentiment", "Count"]
    color_map = {
        "Positive": PALETTE["positive"],
        "Negative": PALETTE["negative"],
        "Neutral": PALETTE["neutral"],
    }
    fig_sent = px.pie(
        sent_counts,
        names="Sentiment",
        values="Count",
        hole=0.52,
        color="Sentiment",
        color_discrete_map=color_map,
    )
    fig_sent.update_traces(textposition="inside", textinfo="percent+label")
    st.plotly_chart(style_plotly_fig(fig_sent, "Sentiment Breakdown", height=360), use_container_width=True)

with ch2:
    if summary["rating_distribution"]:
        rating_df = (
            cleaned_df["Rating"]
            .dropna()
            .round()
            .astype(int)
            .value_counts()
            .sort_index()
            .reset_index()
        )
        rating_df.columns = ["Star Rating", "Reviews"]
        rating_df["Star Rating"] = rating_df["Star Rating"].astype(str) + " ★"
        fig_rate = px.bar(
            rating_df,
            x="Star Rating",
            y="Reviews",
            color="Reviews",
            color_continuous_scale=["#3B82F6", "#06B6D4"],
            text="Reviews",
        )
        fig_rate.update_traces(textposition="outside")
        fig_rate.update_layout(coloraxis_showscale=False)
        st.plotly_chart(style_plotly_fig(fig_rate, "Star Rating Distribution", height=360), use_container_width=True)
    else:
        st.info("No numeric rating column mapped; star rating distribution is hidden.")

st.subheader("Cleaned Dataset Preview")
display_cols = [c for c in ["Unique_ID", "Product_Name", "Product_Category", "Rating", "Sentiment", "Date", "Review_Text_Raw"] if c in cleaned_df.columns]
st.dataframe(cleaned_df[display_cols].head(15), use_container_width=True, hide_index=True)
