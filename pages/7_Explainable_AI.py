"""Explainable AI — Global Coefficient Importance & Local Prediction Breakdown."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from src.explainability import (
    EXPLAINABILITY_DISCLAIMER,
    explain_single_prediction,
    get_global_feature_importance,
)
from src.ui_components import PALETTE, render_hero, render_sidebar, style_plotly_fig


st.set_page_config(page_title="Explainable AI | Amazon Review Intelligence", page_icon="🔎", layout="wide")
render_sidebar()

render_hero(
    "Explainable AI (XAI)",
    "Inspect which TF-IDF unigrams and bigrams push Logistic Regression and Linear SVM predictions toward Positive or Negative sentiment.",
)

st.warning(f"**Important Interpretability Caveat:** {EXPLAINABILITY_DISCLAIMER}")

training_output = st.session_state.get("training_output")
active_bundle = st.session_state.get("active_model_bundle")

model_options = {}
if training_output is not None:
    for name, res in training_output["model_results"].items():
        model_options[f"{name} (Current Session)"] = {
            "pipeline": res["pipeline"],
            "model_name": name,
            "preprocessing_config": training_output["preprocessing_config"],
        }

if active_bundle is not None:
    label = f"{active_bundle['model_name']} (Active Saved)"
    if label not in model_options:
        model_options[label] = active_bundle

if not model_options:
    st.warning("No trained model available. Please train models in **Model Training** first.")
    st.stop()

col_sel, col_n = st.columns([2, 1])
with col_sel:
    chosen_label = st.selectbox("Select Trained Model to Explain", options=list(model_options.keys()))
with col_n:
    top_n = st.slider("Top Influential Features", min_value=5, max_value=30, value=15)

chosen_bundle = model_options[chosen_label]
global_exp = get_global_feature_importance(chosen_bundle["pipeline"], top_n=top_n)

if not global_exp["supported"]:
    st.info(global_exp["reason"])
    st.stop()

st.caption(f"Explanation Method: **{global_exp['method']}**")

pos_df = global_exp["positive_features"]
neg_df = global_exp["negative_features"]

c1, c2 = st.columns(2)
with c1:
    if not pos_df.empty:
        fig_pos = px.bar(
            pos_df.sort_values("Weight", ascending=True),
            x="Weight",
            y="Term",
            orientation="h",
            color_discrete_sequence=[PALETTE["positive"]],
        )
        st.plotly_chart(style_plotly_fig(fig_pos, f"Top {top_n} Positive Sentiment Words", height=440), use_container_width=True)
        with st.expander("View Positive Feature Weights Table"):
            st.dataframe(pos_df, use_container_width=True, hide_index=True)

with c2:
    if not neg_df.empty:
        fig_neg = px.bar(
            neg_df.sort_values("Weight", ascending=False),
            x="Weight",
            y="Term",
            orientation="h",
            color_discrete_sequence=[PALETTE["negative"]],
        )
        st.plotly_chart(style_plotly_fig(fig_neg, f"Top {top_n} Negative Sentiment Words", height=440), use_container_width=True)
        with st.expander("View Negative Feature Weights Table"):
            st.dataframe(neg_df, use_container_width=True, hide_index=True)

# ------------------------------------------------------------------
# Per-Review Local Explanation
# ------------------------------------------------------------------
st.divider()
st.subheader("Single-Review Feature Contribution Inspector")

sample_text = st.text_area(
    "Enter any review to inspect word-by-word `TF-IDF × Coefficient` contributions:",
    value="Great sound quality and fast shipping, however the battery life is not impressive.",
    height=100,
)

if st.button("Explain Review Prediction", type="primary"):
    local_exp = explain_single_prediction(sample_text, chosen_bundle, top_n=12)
    if not local_exp["supported"]:
        st.info(local_exp["reason"])
    elif local_exp["contributions"].empty:
        st.info(local_exp.get("note", "No matching vocabulary features found."))
    else:
        st.caption(f"Cleaned tokens: `{local_exp['cleaned_text']}`")
        cdf = local_exp["contributions"]
        fig_local = px.bar(
            cdf.sort_values("Contribution", ascending=True),
            x="Contribution",
            y="Term",
            orientation="h",
            color="Direction",
            color_discrete_map={"Positive": PALETTE["positive"], "Negative": PALETTE["negative"]},
        )
        st.plotly_chart(style_plotly_fig(fig_local, "Word Contributions for This Review", height=380), use_container_width=True)
        st.dataframe(cdf, use_container_width=True, hide_index=True)
