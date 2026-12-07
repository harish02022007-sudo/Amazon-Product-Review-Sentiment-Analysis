"""Interactive Model Comparison, Confusion Matrices, and Classification Reports."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import seaborn as sns
import streamlit as st

from src.evaluation import classification_report_to_df
from src.ui_components import PALETTE, render_hero, render_kpi_card, render_sidebar, style_plotly_fig


st.set_page_config(page_title="Model Comparison | Amazon Review Intelligence", page_icon="⚖️", layout="wide")
render_sidebar()

render_hero(
    "Model Comparison & Diagnostics",
    "Compare Accuracy, Macro Precision, Recall, F1-Score, Confusion Matrices, and Classification Reports across trained models.",
)

training_output = st.session_state.get("training_output")
if training_output is None:
    st.warning("No training run found in this session. Go to **Model Training** and train the models first.")
    st.stop()

comparison_df: pd.DataFrame = training_output["comparison_df"]
model_results = training_output["model_results"]
best_name = training_output["best_model_name"]
best_metrics = model_results[best_name]["metrics"]

k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card("Selected Best Model", best_name, "Highest Test F1-Score (Macro)")
with k2:
    render_kpi_card("Best F1-Score (Macro)", f"{best_metrics['f1_score']:.4f}", f"Weighted: {best_metrics['f1_weighted']:.4f}")
with k3:
    render_kpi_card("Best Precision (Macro)", f"{best_metrics['precision']:.4f}", f"Recall: {best_metrics['recall']:.4f}")
with k4:
    render_kpi_card("Best Accuracy", f"{best_metrics['accuracy']:.4f}", f"Test samples: {training_output['split_info']['test_samples']:,}")

st.info(
    "**Why F1-Score over Accuracy?** In real product review datasets, positive reviews often outnumber negative ones. "
    "A model that ignores minority negative reviews can still achieve high accuracy, whereas **Macro F1-Score** requires "
    "strong precision and recall on every sentiment class."
)

# ------------------------------------------------------------------
# 1. Comparison Table & Grouped Bar Chart
# ------------------------------------------------------------------
st.subheader("Model Leaderboard")
st.dataframe(comparison_df, use_container_width=True, hide_index=True)

melted = comparison_df.melt(
    id_vars=["Model"],
    value_vars=["Accuracy", "Precision (Macro)", "Recall (Macro)", "F1-Score (Macro)"],
    var_name="Metric",
    value_name="Score",
)

c1, c2 = st.columns([2, 1])
with c1:
    fig_comp = px.bar(
        melted,
        x="Model",
        y="Score",
        color="Metric",
        barmode="group",
        text_auto=".3f",
        color_discrete_sequence=[PALETTE["electric_blue"], PALETTE["cyan"], PALETTE["positive"], PALETTE["indigo"]],
    )
    fig_comp.update_yaxes(range=[0, 1.12])
    st.plotly_chart(style_plotly_fig(fig_comp, "Evaluation Metrics by Model", height=400), use_container_width=True)

with c2:
    fig_time = px.bar(
        comparison_df,
        x="Model",
        y="Training Time (s)",
        color="Training Time (s)",
        color_continuous_scale=["#06B6D4", "#3B82F6"],
        text_auto=".3f",
    )
    fig_time.update_layout(coloraxis_showscale=False)
    st.plotly_chart(style_plotly_fig(fig_time, "Training Speed Comparison", height=400), use_container_width=True)

# ------------------------------------------------------------------
# 2. Detailed Per-Model Confusion Matrix & Classification Report
# ------------------------------------------------------------------
st.divider()
st.subheader("Detailed Model Inspection")

model_names = list(model_results.keys())
inspected_model = st.selectbox(
    "Select Model to Inspect",
    options=model_names,
    index=model_names.index(best_name),
)

res = model_results[inspected_model]
m = res["metrics"]
labels = m["labels"]
cm = np.array(m["confusion_matrix"])

cm_col, rep_col = st.columns([1, 1.3])
with cm_col:
    is_dark = st.session_state.get("theme_mode", "dark") == "dark"
    bg_hex = "#0F1E3A" if is_dark else "#FFFFFF"
    fg_hex = "#E2E8F0" if is_dark else "#0F172A"

    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    fig.patch.set_facecolor(bg_hex)
    ax.set_facecolor(bg_hex)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        cbar=False,
        ax=ax,
        annot_kws={"size": 13, "weight": "bold"},
    )
    ax.set_xlabel("Predicted Label", color=fg_hex, fontsize=11)
    ax.set_ylabel("True Label", color=fg_hex, fontsize=11)
    ax.set_title(f"Confusion Matrix — {inspected_model}", color=fg_hex, fontsize=12, pad=10)
    ax.tick_params(colors=fg_hex)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

with rep_col:
    st.markdown(f"**Classification Report — {inspected_model}**")
    report_df = classification_report_to_df(m["classification_report"])
    st.dataframe(report_df, use_container_width=True, hide_index=True)
