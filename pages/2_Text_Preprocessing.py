"""Interactive NLP Text Preprocessing Configuration & Comparison."""

from __future__ import annotations

import streamlit as st

from src.preprocessing import (
    NEGATION_WORDS,
    PreprocessingConfig,
    clean_text,
    get_preprocessing_examples,
)
from src.ui_components import render_hero, render_sidebar


st.set_page_config(page_title="Text Preprocessing | Amazon Review Intelligence", page_icon="🧹", layout="wide")
render_sidebar()

render_hero(
    "Text Preprocessing Studio",
    "Configure noise removal, negation preservation, and normalization (lemmatization or stemming) before TF-IDF training.",
)

current_cfg: PreprocessingConfig = st.session_state.get("prep_config", PreprocessingConfig())

c1, c2, c3 = st.columns(3)
with c1:
    st.markdown("**Normalization & Noise Removal**")
    lowercase = st.checkbox("Convert to lowercase", value=current_cfg.lowercase)
    remove_html = st.checkbox("Remove HTML tags (`<br />`, `<p>`)", value=current_cfg.remove_html)
    remove_urls = st.checkbox("Remove URLs (`http://`, `www.`)", value=current_cfg.remove_urls)
    expand_contractions = st.checkbox("Expand contractions (`don't` → `do not`)", value=current_cfg.expand_contractions)

with c2:
    st.markdown("**Character & Stopword Handling**")
    remove_special_chars = st.checkbox("Remove punctuation & digits", value=current_cfg.remove_special_chars)
    normalize_whitespace = st.checkbox("Collapse extra whitespace", value=current_cfg.normalize_whitespace)
    remove_stopwords = st.checkbox("Remove English stopwords", value=current_cfg.remove_stopwords)
    preserve_negations = st.checkbox(
        "Preserve negation & contrast words",
        value=current_cfg.preserve_negations,
        disabled=not remove_stopwords,
        help="Keeps critical sentiment words like 'not', 'never', 'no', 'cannot', and 'but'.",
    )

with c3:
    st.markdown("**Word Form Reduction**")
    norm_method = st.radio(
        "Morphological Normalization",
        options=["lemmatize", "stem", "none"],
        index=["lemmatize", "stem", "none"].index(current_cfg.normalization_method),
        format_func=lambda m: {
            "lemmatize": "Lemmatization (WordNet — keeps real dictionary words)",
            "stem": "Stemming (PorterStemmer — faster, chops suffixes)",
            "none": "None (keep full tokens)",
        }[m],
    )

new_cfg = PreprocessingConfig(
    lowercase=lowercase,
    remove_html=remove_html,
    remove_urls=remove_urls,
    expand_contractions=expand_contractions,
    remove_special_chars=remove_special_chars,
    normalize_whitespace=normalize_whitespace,
    remove_stopwords=remove_stopwords,
    preserve_negations=preserve_negations,
    normalization_method=norm_method,
)
st.session_state["prep_config"] = new_cfg

with st.expander("Why Negation Preservation Matters in Sentiment Analysis", expanded=False):
    st.write(
        "Standard stopword lists remove words like `not`, `no`, `never`, and `but`. "
        "Removing `not` turns **'not good at all'** into **'good'**, flipping its sentiment!"
    )
    st.code(", ".join(sorted(list(NEGATION_WORDS))[:24]) + " ...", language="text")

# ------------------------------------------------------------------
# Interactive Live Cleaning Sandbox
# ------------------------------------------------------------------
st.subheader("Interactive Cleaning Sandbox")
sample_input = st.text_area(
    "Test any raw review string to inspect every cleaning transformation:",
    value="<b>Update:</b> I didn't expect this to be NOT bad! See https://example.com/item   Excellent battery life &amp; fast shipping!!!",
    height=90,
)
cleaned_sample = clean_text(sample_input, new_cfg)
sc1, sc2 = st.columns(2)
with sc1:
    st.markdown("**Original Text**")
    st.info(sample_input)
with sc2:
    st.markdown("**Cleaned Output**")
    st.success(cleaned_sample if cleaned_sample else "(empty after cleaning)")

# ------------------------------------------------------------------
# Dataset Before vs After Examples
# ------------------------------------------------------------------
st.subheader("Dataset Before & After Preprocessing Examples")
cleaned_df = st.session_state.get("cleaned_df")
if cleaned_df is None or cleaned_df.empty:
    st.info("Load a dataset on the **Home Dashboard** to preview preprocessing on real reviews.")
else:
    n_examples = st.slider("Number of sample reviews to inspect", min_value=3, max_value=15, value=6)
    # Prioritize showing a mix including rows with HTML/URLs if present
    has_markup = cleaned_df[cleaned_df["Review_Text_Raw"].str.contains(r"<|http|n't|not ", case=False, regex=True, na=False)]
    if len(has_markup) >= n_examples:
        preview_df = has_markup.head(n_examples)
    else:
        preview_df = cleaned_df.head(n_examples)

    examples_df = get_preprocessing_examples(preview_df, text_col="Review_Text_Raw", config=new_cfg, n=n_examples)
    st.dataframe(examples_df, use_container_width=True, hide_index=True)
