"""Live Single-Review Sentiment Prediction with Conditional Confidence & Word Impact."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.prediction import EXAMPLE_REVIEWS, predict_single_review
from src.ui_components import PALETTE, render_hero, render_kpi_card, render_sidebar, style_plotly_fig


st.set_page_config(page_title="Live Sentiment Prediction | Amazon Review Intelligence", page_icon="⚡", layout="wide")
render_sidebar()

render_hero(
    "Live Sentiment Prediction",
    "Test any product review in real time using your trained NLP pipeline, inspect calibrated probabilities when supported, and see influential words.",
)

# Allow choosing either any model from current training session OR the active saved bundle
training_output = st.session_state.get("training_output")
active_bundle = st.session_state.get("active_model_bundle")

model_options = {}
if training_output is not None:
    for name, res in training_output["model_results"].items():
        model_options[f"{name} (Current Session)"] = {
            "pipeline": res["pipeline"],
            "model_name": name,
            "model_version": "session",
            "preprocessing_config": training_output["preprocessing_config"],
            "metrics": res["metrics"],
        }

if active_bundle is not None:
    label = f"{active_bundle['model_name']} (Active Saved: {active_bundle.get('model_version', 'saved')})"
    model_options[label] = active_bundle

if not model_options:
    st.warning("No trained model available. Please train a model in **Model Training** first.")
    st.stop()

chosen_label = st.selectbox("Select Model for Inference", options=list(model_options.keys()))
chosen_bundle = model_options[chosen_label]

# Example review quick-fill buttons
if "live_review_text" not in st.session_state:
    st.session_state["live_review_text"] = "I absolutely love this product. Excellent quality and fast delivery."

st.markdown("**Quick Test Examples**")
ex_cols = st.columns(len(EXAMPLE_REVIEWS))
for idx, ex in enumerate(EXAMPLE_REVIEWS):
    with ex_cols[idx]:
        if st.button(ex["label"], use_container_width=True, key=f"ex_btn_{idx}"):
            st.session_state["live_review_text"] = ex["text"]
            st.rerun()

review_input = st.text_area(
    "Enter Product Review",
    key="live_review_text",
    height=120,
    placeholder="Type or paste an Amazon product review here...",
)

if st.button("Analyze Sentiment", type="primary"):
    try:
        result = predict_single_review(review_input, chosen_bundle, top_n_words=10)
        st.session_state["last_live_result"] = result
    except Exception as exc:
        st.error(f"Prediction error: {exc}")

result = st.session_state.get("last_live_result")
if result is not None:
    sentiment = result["predicted_sentiment"]
    badge_cls = "ari-badge-pos" if sentiment == "Positive" else ("ari-badge-neg" if sentiment == "Negative" else "ari-badge")

    st.divider()
    k1, k2, k3 = st.columns(3)
    with k1:
        st.markdown(
            f"""
            <div class="ari-card">
                <div class="ari-kpi-label">Predicted Sentiment</div>
                <div style="margin-top:0.35rem;">
                    <span class="ari-badge {badge_cls}" style="font-size:1.15rem; padding:0.4rem 0.9rem;">{sentiment}</span>
                </div>
                <div class="ari-kpi-sub">Model: {result['model_name']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k2:
        if result["has_probability"] and result["confidence"] is not None:
            render_kpi_card("Confidence Score", f"{result['confidence'] * 100:.1f}%", "Derived from model predict_proba()")
        else:
            margin = result.get("decision_margin")
            margin_str = f"{margin:+.3f}" if margin is not None else "N/A"
            render_kpi_card("Decision Margin", margin_str, "LinearSVM outputs uncalibrated margin (not probability)")
    with k3:
        render_kpi_card("Preprocessed Tokens", f"{len(result['cleaned_text'].split())}", f"Cleaned: {result['cleaned_text'][:60]}...")

    v_left, v_right = st.columns(2)
    with v_left:
        if result["has_probability"] and result["probabilities"]:
            prob_df = pd.DataFrame(
                [
                    {"Sentiment": cls, "Probability": prob}
                    for cls, prob in result["probabilities"].items()
                ]
            )
            color_map = {
                "Positive": PALETTE["positive"],
                "Negative": PALETTE["negative"],
                "Neutral": PALETTE["neutral"],
            }
            fig_prob = px.bar(
                prob_df,
                x="Sentiment",
                y="Probability",
                color="Sentiment",
                color_discrete_map=color_map,
                text_auto=".1%",
            )
            fig_prob.update_yaxes(range=[0, 1.08])
            fig_prob.update_layout(showlegend=False)
            st.plotly_chart(style_plotly_fig(fig_prob, "Class Probability Distribution", height=340), use_container_width=True)
        else:
            st.info(
                f"**Note on {result['model_name']}:** Linear Support Vector Machine (`LinearSVC`) separates classes "
                "using a geometric hyperplane margin (`decision_function`) and does not natively output calibrated probabilities. "
                "Select Logistic Regression or Multinomial Naive Bayes to inspect class probabilities."
            )

    with v_right:
        exp = result["explanation"]
        if exp["supported"] and not exp["contributions"].empty:
            cdf = exp["contributions"].sort_values("Contribution", ascending=True)
            fig_exp = px.bar(
                cdf,
                x="Contribution",
                y="Term",
                orientation="h",
                color="Direction",
                color_discrete_map={"Positive": PALETTE["positive"], "Negative": PALETTE["negative"]},
            )
            st.plotly_chart(style_plotly_fig(fig_exp, "Top Influencing Terms in This Review", height=340), use_container_width=True)
        elif exp["supported"]:
            st.info(exp.get("note", "No matching vocabulary terms found."))
        else:
            st.info(exp.get("reason", "Word-level contributions unavailable for this classifier."))
