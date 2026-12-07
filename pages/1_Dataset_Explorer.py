"""Interactive Data Exploration, Filtering, Word Clouds, and Pagination."""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import streamlit as st
from wordcloud import WordCloud

from src.data_loader import compute_dataset_summary
from src.feature_extraction import get_top_word_frequencies
from src.preprocessing import PreprocessingConfig, preprocess_texts
from src.ui_components import (
    PALETTE,
    render_hero,
    render_kpi_card,
    render_sidebar,
    style_plotly_fig,
)


st.set_page_config(page_title="Dataset Explorer | Amazon Review Intelligence", page_icon="🔍", layout="wide")
render_sidebar()

render_hero(
    "Dataset Explorer",
    "Filter reviews by sentiment, category, star rating, date range, and keywords. All metrics and charts update dynamically.",
)

cleaned_df = st.session_state.get("cleaned_df")
if cleaned_df is None or cleaned_df.empty:
    st.warning("No cleaned dataset is loaded yet. Please upload or load the sample dataset on the **Home Dashboard**.")
    st.stop()

# ------------------------------------------------------------------
# 1. Interactive Filters
# ------------------------------------------------------------------
with st.expander("Filters & Keyword Search", expanded=True):
    f1, f2, f3, f4 = st.columns(4)

    with f1:
        avail_sentiments = sorted(cleaned_df["Sentiment"].unique().tolist())
        selected_sentiments = st.multiselect(
            "Sentiment",
            options=avail_sentiments,
            default=avail_sentiments,
        )

    with f2:
        avail_categories = sorted(cleaned_df["Product_Category"].unique().tolist())
        selected_categories = st.multiselect(
            "Product Category",
            options=avail_categories,
            default=avail_categories,
        )

    with f3:
        valid_ratings = cleaned_df["Rating"].dropna()
        if not valid_ratings.empty:
            avail_stars = sorted(valid_ratings.round().astype(int).unique().tolist())
            selected_stars = st.multiselect(
                "Star Rating",
                options=avail_stars,
                default=avail_stars,
            )
        else:
            selected_stars = []
            st.caption("No star ratings available")

    with f4:
        keyword_query = st.text_input(
            "Keyword Search",
            placeholder="e.g., battery, broken, fast...",
        )

    date_range = None
    if cleaned_df["Date"].notna().any():
        min_date = cleaned_df["Date"].min().date()
        max_date = cleaned_df["Date"].max().date()
        if min_date < max_date:
            date_range = st.date_input(
                "Date Range",
                value=(min_date, max_date),
                min_value=min_date,
                max_value=max_date,
            )

filtered = cleaned_df.copy()
if selected_sentiments:
    filtered = filtered[filtered["Sentiment"].isin(selected_sentiments)]
else:
    filtered = filtered.iloc[0:0]

if selected_categories:
    filtered = filtered[filtered["Product_Category"].isin(selected_categories)]
else:
    filtered = filtered.iloc[0:0]

if selected_stars and filtered["Rating"].notna().any():
    filtered = filtered[filtered["Rating"].round().astype("Int64").isin(selected_stars)]

if date_range and isinstance(date_range, tuple) and len(date_range) == 2:
    start_d, end_d = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
    filtered = filtered[(filtered["Date"].isna()) | ((filtered["Date"] >= start_d) & (filtered["Date"] <= end_d))]

if keyword_query.strip():
    q = keyword_query.strip()
    filtered = filtered[
        filtered["Review_Text_Raw"].str.contains(q, case=False, na=False)
        | filtered["Product_Name"].str.contains(q, case=False, na=False)
    ]

if filtered.empty:
    st.warning("No reviews match the active filters. Adjust your filter selection.")
    st.stop()

# ------------------------------------------------------------------
# 2. Filtered KPI Metrics
# ------------------------------------------------------------------
summary = compute_dataset_summary(filtered)

k1, k2, k3, k4, k5 = st.columns(5)
with k1:
    render_kpi_card("Filtered Reviews", f"{summary['total_reviews']:,}", f"of {len(cleaned_df):,} total")
with k2:
    render_kpi_card("Positive", f"{summary['positive_reviews']:,}", f"{summary['positive_pct']:.1f}%")
with k3:
    render_kpi_card("Negative", f"{summary['negative_reviews']:,}", f"{summary['negative_pct']:.1f}%")
with k4:
    if summary["neutral_reviews"] > 0:
        render_kpi_card("Neutral", f"{summary['neutral_reviews']:,}", f"{summary['neutral_pct']:.1f}%")
    else:
        render_kpi_card("Categories", f"{filtered['Product_Category'].nunique():,}", "Active in filter")
with k5:
    avg_txt = f"{summary['average_rating']:.2f} ★" if summary["average_rating"] is not None else "N/A"
    render_kpi_card("Average Rating", avg_txt, "Filtered mean")

# ------------------------------------------------------------------
# 3. Interactive Visualizations
# ------------------------------------------------------------------
color_map = {
    "Positive": PALETTE["positive"],
    "Negative": PALETTE["negative"],
    "Neutral": PALETTE["neutral"],
}

c_left, c_right = st.columns(2)
with c_left:
    sent_df = filtered["Sentiment"].value_counts().reset_index()
    sent_df.columns = ["Sentiment", "Count"]
    fig_sent = px.bar(
        sent_df,
        x="Sentiment",
        y="Count",
        color="Sentiment",
        color_discrete_map=color_map,
        text="Count",
    )
    fig_sent.update_traces(textposition="outside")
    fig_sent.update_layout(showlegend=False)
    st.plotly_chart(style_plotly_fig(fig_sent, "Positive vs Negative Sentiment"), use_container_width=True)

with c_right:
    if filtered["Rating"].notna().any():
        r_df = filtered["Rating"].dropna().round().astype(int).value_counts().sort_index().reset_index()
        r_df.columns = ["Rating", "Count"]
        r_df["Rating"] = r_df["Rating"].astype(str) + " ★"
        fig_r = px.bar(
            r_df,
            x="Rating",
            y="Count",
            color="Count",
            color_continuous_scale=["#2563EB", "#06B6D4"],
            text="Count",
        )
        fig_r.update_traces(textposition="outside")
        fig_r.update_layout(coloraxis_showscale=False)
        st.plotly_chart(style_plotly_fig(fig_r, "Rating Distribution"), use_container_width=True)
    else:
        st.info("Rating chart unavailable because no numeric ratings exist in the filtered subset.")

c_cat, c_trend = st.columns(2)
with c_cat:
    if filtered["Product_Category"].nunique() > 1 or filtered["Product_Category"].iloc[0] != "Uncategorized":
        cat_df = (
            filtered.groupby(["Product_Category", "Sentiment"])
            .size()
            .reset_index(name="Count")
        )
        fig_cat = px.bar(
            cat_df,
            x="Product_Category",
            y="Count",
            color="Sentiment",
            barmode="group",
            color_discrete_map=color_map,
        )
        st.plotly_chart(style_plotly_fig(fig_cat, "Product Category Sentiment Comparison"), use_container_width=True)
    else:
        st.info("Map a `Product_Category` column to compare sentiment across categories.")

with c_trend:
    dated = filtered.dropna(subset=["Date"]).copy()
    if not dated.empty:
        dated["Month"] = dated["Date"].dt.to_period("M").astype(str)
        trend_df = (
            dated.groupby(["Month", "Sentiment"])
            .size()
            .reset_index(name="Count")
            .sort_values("Month")
        )
        fig_trend = px.line(
            trend_df,
            x="Month",
            y="Count",
            color="Sentiment",
            markers=True,
            color_discrete_map=color_map,
        )
        st.plotly_chart(style_plotly_fig(fig_trend, "Monthly Review Trends"), use_container_width=True)
    else:
        st.info("No valid dates available for monthly review trends.")

# ------------------------------------------------------------------
# 4. Top Words & Word Clouds
# ------------------------------------------------------------------
prep_cfg: PreprocessingConfig = st.session_state.get("prep_config", PreprocessingConfig())
cleaned_filtered_texts = preprocess_texts(filtered["Review_Text_Raw"], prep_cfg)

w_left, w_right = st.columns([1, 1])
with w_left:
    top_words_df = get_top_word_frequencies(cleaned_filtered_texts, top_n=20, ngram_range=(1, 1))
    if not top_words_df.empty:
        fig_words = px.bar(
            top_words_df.sort_values("Count", ascending=True),
            x="Count",
            y="Term",
            orientation="h",
            color="Count",
            color_continuous_scale=["#1D4ED8", "#06B6D4"],
        )
        fig_words.update_layout(coloraxis_showscale=False)
        st.plotly_chart(style_plotly_fig(fig_words, "Top 20 Frequently Occurring Words", height=440), use_container_width=True)
    else:
        st.info("Not enough words to compute frequency chart.")

with w_right:
    st.markdown("#### Sentiment Word Clouds")
    wc_tab_pos, wc_tab_neg = st.tabs(["Positive Word Cloud", "Negative Word Cloud"])

    is_dark = st.session_state.get("theme_mode", "dark") == "dark"
    wc_bg = "#0F1E3A" if is_dark else "#FFFFFF"

    def _render_wc(texts, colormap: str, empty_msg: str):
        joined = " ".join([t for t in texts if t.strip()])
        if not joined.strip():
            st.info(empty_msg)
            return
        wc = WordCloud(
            width=700,
            height=380,
            background_color=wc_bg,
            colormap=colormap,
            max_words=100,
            collocations=False,
        ).generate(joined)
        fig, ax = plt.subplots(figsize=(7, 3.8))
        fig.patch.set_facecolor(wc_bg)
        ax.imshow(wc, interpolation="bilinear")
        ax.axis("off")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with wc_tab_pos:
        pos_texts = [t for t, s in zip(cleaned_filtered_texts, filtered["Sentiment"]) if s == "Positive"]
        _render_wc(pos_texts, "YlGnBu", "No positive reviews in current filter.")

    with wc_tab_neg:
        neg_texts = [t for t, s in zip(cleaned_filtered_texts, filtered["Sentiment"]) if s == "Negative"]
        _render_wc(neg_texts, "YlOrRd", "No negative reviews in current filter.")

# ------------------------------------------------------------------
# 5. Sorting & Paginated Review Explorer Table
# ------------------------------------------------------------------
st.subheader("Browse Filtered Reviews")
s1, s2, s3 = st.columns([2, 1, 1])
with s1:
    sort_options = [c for c in ["Date", "Rating", "Sentiment", "Product_Category", "Product_Name"] if c in filtered.columns]
    sort_col = st.selectbox("Sort By", options=sort_options, index=0)
with s2:
    sort_asc = st.selectbox("Order", options=["Descending", "Ascending"], index=0) == "Ascending"
with s3:
    page_size = st.selectbox("Rows per Page", options=[10, 25, 50, 100], index=1)

sorted_df = filtered.sort_values(by=sort_col, ascending=sort_asc, na_position="last").reset_index(drop=True)
total_pages = max(1, math.ceil(len(sorted_df) / page_size))

p_col1, p_col2 = st.columns([1, 3])
with p_col1:
    page_num = st.number_input("Page", min_value=1, max_value=total_pages, value=1, step=1)
with p_col2:
    st.caption(f"Showing page {page_num} of {total_pages} ({len(sorted_df):,} matching reviews)")

start_idx = (page_num - 1) * page_size
end_idx = start_idx + page_size
display_cols = [c for c in ["Unique_ID", "Product_Name", "Product_Category", "Rating", "Sentiment", "Date", "Review_Text_Raw"] if c in sorted_df.columns]
st.dataframe(sorted_df.iloc[start_idx:end_idx][display_cols], use_container_width=True, hide_index=True)
