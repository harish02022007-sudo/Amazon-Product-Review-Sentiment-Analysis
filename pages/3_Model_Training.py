"""TF-IDF Configuration, Leak-Free ML Model Training, and Joblib Persistence."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.feature_extraction import TfidfConfig
from src.model_training import (
    DEFAULT_MODELS_DIR,
    SUPPORTED_MODELS,
    list_saved_models,
    load_model_bundle,
    load_model_history,
    save_model_bundle,
    train_and_compare_models,
)
from src.preprocessing import PreprocessingConfig
from src.ui_components import render_hero, render_kpi_card, render_sidebar


st.set_page_config(page_title="Model Training | Amazon Review Intelligence", page_icon="🧠", layout="wide")
render_sidebar()

render_hero(
    "Machine Learning Model Training",
    "Train and compare Logistic Regression, Multinomial Naive Bayes, and Linear SVM inside leak-free TF-IDF pipelines.",
)

cleaned_df = st.session_state.get("cleaned_df")
if cleaned_df is None or cleaned_df.empty:
    st.warning("No cleaned dataset loaded. Please upload or load a dataset on the **Home Dashboard** first.")
    st.stop()

with st.expander("How Data Leakage Prevention Works Here", expanded=False):
    st.markdown(
        """
        1. **Split First:** `train_test_split` divides reviews into training and test subsets *before* TF-IDF learns any vocabulary or IDF weights.
        2. **Pipeline Encapsulation:** Each classifier is wrapped inside an `sklearn.pipeline.Pipeline([('tfidf', ...), ('classifier', ...)])`.
        3. **Stratification & Reproducibility:** Stratified sampling preserves the class ratio across splits using your fixed `random_state`.
        """
    )

# ------------------------------------------------------------------
# 1. Training Configuration
# ------------------------------------------------------------------
st.subheader("Pipeline & Hyperparameter Configuration")

c1, c2, c3 = st.columns(3)
with c1:
    test_size = st.slider("Test Set Size", min_value=0.10, max_value=0.40, value=0.20, step=0.05)
    random_state = st.number_input("Random State (Seed)", min_value=0, max_value=99999, value=42, step=1)
with c2:
    max_features = st.select_slider(
        "TF-IDF Max Features",
        options=[1000, 2500, 5000, 10000, 15000, 20000],
        value=5000,
    )
    ngram_label = st.selectbox(
        "N-gram Range",
        options=["Unigrams (1, 1)", "Unigrams + Bigrams (1, 2)", "Unigrams to Trigrams (1, 3)"],
        index=1,
    )
    ngram_map = {
        "Unigrams (1, 1)": (1, 1),
        "Unigrams + Bigrams (1, 2)": (1, 2),
        "Unigrams to Trigrams (1, 3)": (1, 3),
    }
with c3:
    selected_models = st.multiselect(
        "Models to Train & Compare",
        options=SUPPORTED_MODELS,
        default=SUPPORTED_MODELS,
    )
    use_balanced = st.checkbox(
        "Use `class_weight='balanced'` (for LR & Linear SVM)",
        value=True,
        help="Helps prevent majority-class bias when Positive reviews outnumber Negative reviews.",
    )

prep_cfg: PreprocessingConfig = st.session_state.get("prep_config", PreprocessingConfig())
st.caption(
    f"Active Preprocessing: lowercase={prep_cfg.lowercase}, remove_stopwords={prep_cfg.remove_stopwords}, "
    f"preserve_negations={prep_cfg.preserve_negations}, normalization={prep_cfg.normalization_method}"
)

if st.button("Train & Evaluate Selected Models", type="primary", use_container_width=False):
    if not selected_models:
        st.error("Select at least one model to train.")
    else:
        with st.spinner("Splitting dataset, fitting TF-IDF pipelines on training data, and evaluating on test set..."):
            try:
                tfidf_cfg = TfidfConfig(
                    max_features=int(max_features),
                    ngram_range=ngram_map[ngram_label],
                )
                output = train_and_compare_models(
                    df=cleaned_df,
                    text_col="Review_Text_Raw",
                    target_col="Sentiment",
                    preprocessing_config=prep_cfg,
                    tfidf_config=tfidf_cfg,
                    test_size=float(test_size),
                    random_state=int(random_state),
                    class_weight="balanced" if use_balanced else None,
                    selected_models=selected_models,
                )
                st.session_state["training_output"] = output

                # Auto-save best model and activate it in session
                best_name = output["best_model_name"]
                saved_path = save_model_bundle(output, model_name=best_name, models_dir=DEFAULT_MODELS_DIR)
                st.session_state["active_model_bundle"] = load_model_bundle(saved_path)
                st.session_state["active_model_source"] = saved_path.name
                st.success(
                    f"Training complete! Best model by Test F1-score: **{best_name}** "
                    f"(saved as `{saved_path.name}`)."
                )
            except Exception as exc:
                st.error(f"Training failed: {exc}")

# ------------------------------------------------------------------
# 2. Latest Training Summary
# ------------------------------------------------------------------
training_output = st.session_state.get("training_output")
if training_output is not None:
    split_info = training_output["split_info"]
    best_name = training_output["best_model_name"]
    best_metrics = training_output["model_results"][best_name]["metrics"]

    st.subheader("Training Run Results")
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Best Model (by F1)", best_name, f"Stratified: {split_info['stratified']}")
    with k2:
        render_kpi_card("Train / Test Split", f"{split_info['train_samples']:,} / {split_info['test_samples']:,}", f"Test ratio: {split_info['test_size']:.0%}")
    with k3:
        render_kpi_card("Best Test F1 (Macro)", f"{best_metrics['f1_score']:.4f}", f"Weighted F1: {best_metrics['f1_weighted']:.4f}")
    with k4:
        render_kpi_card("Best Test Accuracy", f"{best_metrics['accuracy']:.4f}", f"Vocab size: {training_output['model_results'][best_name]['vocabulary_size']:,}")

    st.dataframe(training_output["comparison_df"], use_container_width=True, hide_index=True)

# ------------------------------------------------------------------
# 3. Model Management (Save, Load, Version & Evaluation History)
# ------------------------------------------------------------------
st.divider()
st.subheader("Model Artifact Management (Joblib)")

m_left, m_right = st.columns(2)
with m_left:
    if training_output is not None:
        save_choice = st.selectbox(
            "Save Specific Trained Model",
            options=list(training_output["model_results"].keys()),
            index=list(training_output["model_results"].keys()).index(training_output["best_model_name"]),
        )
        version_input = st.text_input("Optional Version Tag", placeholder="e.g., v1.1-bigrams")
        if st.button("Save Selected Model to Disk"):
            path = save_model_bundle(
                training_output,
                model_name=save_choice,
                models_dir=DEFAULT_MODELS_DIR,
                version_tag=version_input.strip() or None,
            )
            st.success(f"Saved `{save_choice}` to `models/{path.name}` and updated evaluation history.")
    else:
        st.info("Train models above to save new artifacts.")

with m_right:
    saved_files = list_saved_models(DEFAULT_MODELS_DIR)
    if saved_files:
        selected_file = st.selectbox(
            "Load Saved Model Artifact (.joblib)",
            options=saved_files,
            format_func=lambda p: p.name,
        )
        if st.button("Activate Selected Saved Model"):
            try:
                bundle = load_model_bundle(selected_file)
                st.session_state["active_model_bundle"] = bundle
                st.session_state["active_model_source"] = selected_file.name
                st.success(f"Activated `{bundle['model_name']}` ({bundle.get('model_version', '')}).")
                st.rerun()
            except Exception as exc:
                st.error(f"Failed to load model: {exc}")
    else:
        st.info("No saved `.joblib` model artifacts found in `models/` yet.")

history = load_model_history(DEFAULT_MODELS_DIR)
if history:
    st.subheader("Model Evaluation History")
    hist_df = pd.DataFrame(history)[
        [
            "model_version",
            "model_name",
            "f1_macro",
            "f1_weighted",
            "accuracy",
            "precision_macro",
            "recall_macro",
            "train_samples",
            "test_samples",
            "vocabulary_size",
            "trained_at",
        ]
    ].sort_values("trained_at", ascending=False)
    st.dataframe(hist_df, use_container_width=True, hide_index=True)
