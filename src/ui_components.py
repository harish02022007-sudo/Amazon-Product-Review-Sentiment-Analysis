"""Shared Streamlit UI styling, session state management, and chart helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import plotly.graph_objects as go
import streamlit as st

from src.data_loader import ColumnMapping, load_csv_file, prepare_dataset
from src.model_training import DEFAULT_MODELS_DIR, load_model_bundle
from src.preprocessing import PreprocessingConfig


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DATASET_PATH = PROJECT_ROOT / "data" / "sample_amazon_reviews.csv"

PALETTE = {
    "electric_blue": "#3B82F6",
    "cyan": "#06B6D4",
    "positive": "#10B981",
    "negative": "#F43F5E",
    "neutral": "#F59E0B",
    "indigo": "#6366F1",
}


def init_session_state() -> None:
    """Initialize all shared Streamlit session state keys safely."""
    defaults: Dict[str, Any] = {
        "theme_mode": "dark",
        "raw_df": None,
        "dataset_name": None,
        "cleaned_df": None,
        "cleaning_report": None,
        "column_mapping": None,
        "use_existing_sentiment": False,
        "exclude_neutral": True,
        "prep_config": PreprocessingConfig(),
        "training_output": None,
        "active_model_bundle": None,
        "active_model_source": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

    # Auto-load saved latest model artifact if none is active in session
    if st.session_state["active_model_bundle"] is None:
        latest_path = DEFAULT_MODELS_DIR / "latest_best_model.joblib"
        if latest_path.exists():
            try:
                st.session_state["active_model_bundle"] = load_model_bundle(latest_path)
                st.session_state["active_model_source"] = latest_path.name
            except Exception:
                pass


def apply_custom_theme() -> None:
    """Inject modern dark-navy / light-mode CSS cards and typography."""
    is_dark = st.session_state.get("theme_mode", "dark") == "dark"

    if is_dark:
        bg_main = "#071124"
        bg_sidebar = "#0B1730"
        bg_card = "#0F1E3A"
        border_col = "rgba(56, 189, 248, 0.18)"
        text_primary = "#F1F5F9"
        text_secondary = "#94A3B8"
        shadow = "0 6px 20px rgba(2, 8, 23, 0.45)"
    else:
        bg_main = "#F4F7FB"
        bg_sidebar = "#FFFFFF"
        bg_card = "#FFFFFF"
        border_col = "rgba(37, 99, 235, 0.16)"
        text_primary = "#0F172A"
        text_secondary = "#475569"
        shadow = "0 4px 16px rgba(15, 23, 42, 0.08)"

    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {bg_main};
            color: {text_primary};
        }}
        section[data-testid="stSidebar"] {{
            background-color: {bg_sidebar};
            border-right: 1px solid {border_col};
        }}
        .ari-card {{
            background: {bg_card};
            border: 1px solid {border_col};
            border-radius: 14px;
            padding: 1.15rem 1.3rem;
            box-shadow: {shadow};
            margin-bottom: 1rem;
        }}
        .ari-hero {{
            background: linear-gradient(135deg, rgba(37, 99, 235, 0.20), rgba(6, 182, 212, 0.14));
            border: 1px solid rgba(6, 182, 212, 0.35);
            border-radius: 16px;
            padding: 1.5rem 1.75rem;
            margin-bottom: 1.25rem;
            box-shadow: {shadow};
        }}
        .ari-hero h1 {{
            margin: 0 0 0.35rem 0;
            font-size: 1.85rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: {text_primary};
        }}
        .ari-hero p {{
            margin: 0;
            color: {text_secondary};
            font-size: 0.98rem;
        }}
        .ari-kpi-label {{
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: {text_secondary};
            margin-bottom: 0.25rem;
            font-weight: 600;
        }}
        .ari-kpi-value {{
            font-size: 1.65rem;
            font-weight: 700;
            color: {text_primary};
            line-height: 1.2;
        }}
        .ari-kpi-sub {{
            font-size: 0.80rem;
            color: #06B6D4;
            margin-top: 0.2rem;
        }}
        .ari-badge {{
            display: inline-block;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            background: rgba(6, 182, 212, 0.15);
            color: #06B6D4;
            border: 1px solid rgba(6, 182, 212, 0.35);
        }}
        .ari-badge-pos {{
            background: rgba(16, 185, 129, 0.16);
            color: #10B981;
            border: 1px solid rgba(16, 185, 129, 0.35);
        }}
        .ari-badge-neg {{
            background: rgba(244, 63, 94, 0.16);
            color: #F43F5E;
            border: 1px solid rgba(244, 63, 94, 0.35);
        }}
        div[data-testid="stMetric"] {{
            background: {bg_card};
            border: 1px solid {border_col};
            border-radius: 12px;
            padding: 0.85rem 1rem;
            box-shadow: {shadow};
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtitle: str = "") -> None:
    """Render a clean rounded KPI card."""
    sub_html = f'<div class="ari-kpi-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="ari-card">
            <div class="ari-kpi-label">{label}</div>
            <div class="ari-kpi-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_hero(title: str, subtitle: str) -> None:
    """Render a subtle gradient hero header."""
    st.markdown(
        f"""
        <div class="ari-hero">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar() -> None:
    """Render shared sidebar status, theme toggle, and quick sample loader."""
    init_session_state()
    apply_custom_theme()

    with st.sidebar:
        st.markdown("### Amazon Review Intelligence")
        st.caption("AI-Powered Product Review Sentiment Analyzer")

        dark_enabled = st.toggle(
            "Dark Navy Mode",
            value=(st.session_state["theme_mode"] == "dark"),
            key="sidebar_theme_toggle",
        )
        new_mode = "dark" if dark_enabled else "light"
        if new_mode != st.session_state["theme_mode"]:
            st.session_state["theme_mode"] = new_mode
            st.rerun()

        st.divider()
        st.markdown("**Workspace Status**")

        cleaned_df = st.session_state.get("cleaned_df")
        if cleaned_df is not None:
            st.success(f"Dataset: {len(cleaned_df):,} clean reviews")
            if st.session_state.get("dataset_name"):
                st.caption(f"Source: `{st.session_state['dataset_name']}`")
        else:
            st.info("No dataset loaded yet")

        bundle = st.session_state.get("active_model_bundle")
        if bundle is not None:
            f1 = bundle.get("metrics", {}).get("f1_score", "N/A")
            st.success(f"Model: {bundle['model_name']}")
            st.caption(f"F1 (Macro): `{f1}` | `{bundle.get('model_version', '')}`")
        else:
            st.warning("No trained model loaded")


def style_plotly_fig(fig: go.Figure, title: Optional[str] = None, height: int = 380) -> go.Figure:
    """Apply consistent dark/light styling to a Plotly figure."""
    is_dark = st.session_state.get("theme_mode", "dark") == "dark"
    template = "plotly_dark" if is_dark else "plotly_white"
    font_color = "#E2E8F0" if is_dark else "#0F172A"
    grid_color = "rgba(148, 163, 184, 0.14)" if is_dark else "rgba(15, 23, 42, 0.08)"

    fig.update_layout(
        template=template,
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=font_color, family="sans-serif", size=12),
        margin=dict(l=24, r=20, t=48 if title else 24, b=24),
        title=dict(text=title, font=dict(size=15, color=font_color)) if title else None,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(gridcolor=grid_color, zeroline=False)
    fig.update_yaxes(gridcolor=grid_color, zeroline=False)
    return fig


def load_sample_dataset_into_session() -> bool:
    """Load the bundled sample CSV into session state with default mapping."""
    if not SAMPLE_DATASET_PATH.exists():
        return False

    raw_df = load_csv_file(SAMPLE_DATASET_PATH)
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
    cleaned_df, report = prepare_dataset(
        raw_df,
        mapping=mapping,
        use_existing_sentiment=False,
        exclude_neutral=True,
        deduplicate_reviews=True,
    )
    st.session_state["raw_df"] = raw_df
    st.session_state["dataset_name"] = "sample_amazon_reviews.csv"
    st.session_state["column_mapping"] = mapping
    st.session_state["use_existing_sentiment"] = False
    st.session_state["exclude_neutral"] = True
    st.session_state["cleaned_df"] = cleaned_df
    st.session_state["cleaning_report"] = report
    return True
