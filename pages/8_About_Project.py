"""About Project — Architecture Guide, ML Concepts, and Internship Overview."""

from __future__ import annotations

import streamlit as st

from src.ui_components import render_hero, render_sidebar


st.set_page_config(page_title="About Project | Amazon Review Intelligence", page_icon="📘", layout="wide")
render_sidebar()

render_hero(
    "About Amazon Review Intelligence",
    "Week 3 AIML Internship Portfolio Project — End-to-End NLP Sentiment Classification & Analytics System.",
)

c1, c2 = st.columns(2)
with c1:
    st.markdown(
        """
        <div class="ari-card">
            <h3 style="margin-top:0;">Project Objective</h3>
            <p>
                Automatically classify Amazon product reviews into <strong>Positive</strong> and <strong>Negative</strong>
                sentiment using classical Machine Learning and Natural Language Processing, while providing
                interactive data exploration, transparent model benchmarking, and explainable predictions.
            </p>
            <h4>Core ML Safeguards</h4>
            <ul>
                <li><strong>Zero Test-Set Leakage:</strong> <code>train_test_split</code> runs before TF-IDF fitting; vectorizers fit strictly inside <code>Pipeline.fit(X_train, y_train)</code>.</li>
                <li><strong>Deduplication:</strong> Identical review texts are deduplicated so the same text never appears in both train and test splits.</li>
                <li><strong>Negation Preservation:</strong> Words like <code>not</code>, <code>never</code>, and <code>cannot</code> are excluded from stopword removal and contractions like <code>don't</code> expand to <code>do not</code>.</li>
                <li><strong>Fair Model Selection:</strong> Best model is chosen by <strong>Test Macro F1-Score</strong> rather than raw accuracy alone.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

with c2:
    st.markdown(
        """
        <div class="ari-card">
            <h3 style="margin-top:0;">Modular Architecture (<code>src/</code>)</h3>
            <ul>
                <li><code>src/data_loader.py</code> — Flexible CSV ingestion, schema auto-suggestion, rating/sentiment validation, and cleaning audit trail.</li>
                <li><code>src/preprocessing.py</code> — Reusable HTML/URL removal, contraction expansion, negation-preserving stopword filtering, and stemming/lemmatization.</li>
                <li><code>src/feature_extraction.py</code> — Configurable TF-IDF vectorizer factory and term-frequency analytics.</li>
                <li><code>src/model_training.py</code> — Stratified splitting, Logistic Regression / Multinomial Naive Bayes / Linear SVM pipelines, Joblib serialization, and run history.</li>
                <li><code>src/evaluation.py</code> — Accuracy, Macro/Weighted Precision, Recall, F1-score, Confusion Matrix, and Classification Report builders.</li>
                <li><code>src/prediction.py</code> — Single-review &amp; batch CSV inference with conditional probability reporting.</li>
                <li><code>src/explainability.py</code> — Global coefficient importance and per-review TF-IDF × Weight explanations.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown(
    """
    <div class="ari-card">
        <h3 style="margin-top:0;">Technology Stack</h3>
        <p style="margin-bottom:0;">
            <strong>Language:</strong> Python &nbsp;|&nbsp;
            <strong>ML &amp; NLP:</strong> Scikit-learn, NLTK, Joblib &nbsp;|&nbsp;
            <strong>Data &amp; Viz:</strong> Pandas, NumPy, Plotly, Matplotlib, Seaborn, WordCloud &nbsp;|&nbsp;
            <strong>Web App:</strong> Streamlit &nbsp;|&nbsp;
            <strong>Notebook:</strong> Google Colab-compatible <code>notebooks/sentiment_analysis.ipynb</code>
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)
