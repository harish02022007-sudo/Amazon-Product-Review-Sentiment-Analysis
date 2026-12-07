# Amazon Review Intelligence – AI-Powered Product Review Sentiment Analyzer

An end-to-end, portfolio-quality Machine Learning & Natural Language Processing application built for classifying Amazon product reviews into **Positive** and **Negative** sentiment, featuring an interactive multi-page **Streamlit** analytics dashboard, leak-free **Scikit-learn** pipelines, **Explainable AI**, and a **Google Colab** compatible notebook.

---

## Project Overview

E-commerce platforms generate massive volumes of unstructured customer feedback. **Amazon Review Intelligence** ingests raw product review CSV datasets of varying schemas, cleans and validates the data, applies negation-preserving NLP preprocessing, trains and benchmarks multiple classical ML classifiers inside leak-free TF-IDF pipelines, and delivers interactive analytics, live predictions, batch CSV scoring, and transparent coefficient-based explanations.

### Problem Statement
Manually reading thousands of product reviews to gauge customer satisfaction and identify recurring product issues is slow and unscalable. Furthermore, naive sentiment pipelines often suffer from **test-set data leakage** (fitting vectorizers before splitting), **stopword over-removal** (stripping critical negations like `not` and `never`), and **accuracy bias** on imbalanced review datasets.

### Objectives
- Build a clean, modular, beginner-friendly NLP & ML sentiment analysis system from scratch.
- Support flexible CSV column mapping and automatic data-quality auditing.
- Prevent test-set leakage by splitting data *before* fitting TF-IDF inside `Pipeline` objects.
- Train and compare **Logistic Regression**, **Multinomial Naive Bayes**, and **Linear Support Vector Machine** using **Test Macro F1-Score** for model selection.
- Provide live single-review inference, bulk CSV batch scoring, and honest Explainable AI insights.

---

## Key Features

- **Flexible Dataset Ingestion:** Upload any Amazon product review CSV with auto-suggested column mapping (`Review_Text`, `Rating`, `Review_Header`, `Product_Name`, `Product_Category`, `Date`, `Unique_ID`, or an existing validated sentiment column).
- **Data Cleaning & Leakage Guardrails:** Removes missing/empty reviews, deduplicates identical review texts across splits, validates numeric ratings (`1–5`), maps `1–2 → Negative`, `3 → Neutral`, `4–5 → Positive`, and optionally excludes neutral reviews for binary classification.
- **Interactive Exploration Dashboard:** Dynamic KPIs, sentiment split, rating distribution, category sentiment comparison, monthly review trends, top frequent words, Positive/Negative word clouds, keyword search, sorting, and pagination.
- **Negation-Preserving Preprocessing:** Lowercasing, HTML & URL removal, contraction expansion (`don't → do not`), punctuation handling, negation-safe stopword filtering, and WordNet lemmatization or Porter stemming with live before/after previews.
- **Leak-Free ML Training & Benchmarking:** Configurable test split, TF-IDF max features, n-gram range, and class balancing with Accuracy, Macro/Weighted Precision, Recall, F1-Score, Confusion Matrices, and Classification Reports.
- **Live & Batch Sentiment Prediction:** Real-time review scoring (showing confidence scores *only* when the model outputs `predict_proba`), plus downloadable batch CSV predictions.
- **Explainable AI (XAI):** Global top positive/negative TF-IDF weights and per-review `TF-IDF × Coefficient` contributions for Logistic Regression and Linear SVM, clearly noting statistical correlation vs. causal reasoning.
- **Joblib Model Management:** Versioned `.joblib` pipeline persistence, model loading, and evaluation history tracking.
- **Modern UI:** Dark Navy & Electric Blue/Cyan theme with a sidebar Dark/Light mode toggle.

---

## Technologies Used

- **Language:** Python 3.11
- **Data & Numerics:** Pandas, NumPy
- **ML & NLP:** Scikit-learn, NLTK, Joblib
- **Visualization:** Plotly, Matplotlib, Seaborn, WordCloud
- **Frontend:** Streamlit
- **Notebooks & Testing:** Jupyter / Google Colab (`notebooks/sentiment_analysis.ipynb`), Pytest

---

## ML Workflow

1. **Ingest & Clean:** Load CSV, map columns, drop missing/empty/duplicate/invalid rows, derive sentiment labels (`1–2` Negative, `4–5` Positive; optional `3` Neutral exclusion).
2. **Preprocess:** Strip HTML/URLs, expand contractions (`n't → not`), lowercase, filter stopwords while preserving negations, and lemmatize/stem tokens.
3. **Stratified Split:** Split cleaned reviews into training and test sets (`train_test_split` with `stratify=y` and fixed `random_state=42`) *before* vectorization.
4. **Vectorize & Train:** Fit `TfidfVectorizer` strictly on `X_train` inside `sklearn.pipeline.Pipeline` alongside each classifier.
5. **Evaluate & Select:** Benchmark all models on `X_test` using Accuracy, Precision, Recall, and Macro F1-Score; select and save the top model by Test F1-Score.
6. **Predict & Explain:** Serve consistent preprocessing + inference for live/batch reviews and inspect learned linear feature coefficients.

---

## Dataset Description

- **Bundled Sample Dataset:** `data/sample_amazon_reviews.csv` (1,105 raw rows across 6 product categories with intentional edge cases—missing text, whitespace-only text, out-of-range rating, duplicates, HTML tags, URLs, and 3-star neutral reviews—resulting in **905 clean binary reviews** after cleaning and neutral exclusion: **580 Positive (64.09%)**, **325 Negative (35.91%)**, average rating **3.48 / 5.0**).
- **Custom CSV Uploads:** Any external Amazon product review CSV (such as Kaggle Amazon product review datasets) can be uploaded directly through the **Home Dashboard** using the flexible column mapper.

---

## Model Comparison & Evaluation Results

Measured on the bundled `data/sample_amazon_reviews.csv` dataset (`test_size=0.20`, `random_state=42`, stratified split: **724 train / 181 test**, TF-IDF `max_features=5000`, `ngram_range=(1, 2)`, `class_weight='balanced'`):

| Rank | Model | Accuracy | Precision (Macro) | Recall (Macro) | F1-Score (Macro) | F1-Score (Weighted) |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Logistic Regression | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 2 | Multinomial Naive Bayes | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 3 | Linear Support Vector Machine | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

> **Note:** On the bundled structured sample dataset, n-gram features separate the classes cleanly (`1.0000` test F1 across the 181 held-out samples). When you upload larger, real-world noisy Amazon review CSVs, the dashboard computes and logs actual varied test metrics dynamically—never hardcoded.

---

## Project Structure

```text
amazon-review-intelligence/
├── app.py                          # Home Dashboard (upload, column mapping, cleaning audit, KPIs)
├── requirements.txt                # Python dependencies
├── README.md                       # Project documentation
├── .gitignore                      # Git ignore rules
├── .streamlit/config.toml          # Streamlit dark-navy theme configuration
├── data/
│   ├── .gitkeep
│   └── sample_amazon_reviews.csv   # Built-in sample dataset for immediate testing
├── notebooks/
│   └── sentiment_analysis.ipynb    # Google Colab & VS Code compatible notebook
├── src/
│   ├── __init__.py
│   ├── data_loader.py              # CSV ingestion, column mapping, cleaning & summary metrics
│   ├── preprocessing.py            # Negation-aware NLP cleaning & lemmatization/stemming
│   ├── feature_extraction.py       # Leak-free TF-IDF configuration & word frequencies
│   ├── model_training.py           # Pipeline training, Joblib persistence & history logging
│   ├── evaluation.py               # Accuracy, Precision, Recall, F1 & Confusion Matrix helpers
│   ├── prediction.py               # Single-review & batch CSV prediction logic
│   ├── explainability.py           # Linear model feature weights & local contributions
│   └── ui_components.py            # Shared theme CSS, session state & Plotly styling
├── models/
│   └── .gitkeep                    # Saved .joblib pipelines & model_history.json (gitignored)
├── pages/
│   ├── 1_Dataset_Explorer.py       # Interactive charts, word clouds, filters & pagination
│   ├── 2_Text_Preprocessing.py     # Live preprocessing controls & before/after examples
│   ├── 3_Model_Training.py         # Hyperparameters, training runner & Joblib model manager
│   ├── 4_Model_Comparison.py       # Leaderboard, grouped charts, confusion matrices & reports
│   ├── 5_Live_Prediction.py        # Real-time single review prediction & word contributions
│   ├── 6_Batch_Prediction.py       # Bulk CSV scoring & downloadable predictions CSV
│   ├── 7_Explainable_AI.py         # Global & single-review feature weight visualizations
│   └── 8_About_Project.py          # Architecture guide & ML concepts overview
├── assets/                         # Application screenshots
├── reports/
│   └── .gitkeep
└── tests/
    ├── test_pipeline.py            # Core data, NLP, ML & persistence tests
    └── test_streamlit_ui.py        # Streamlit AppTest UI verification across all 9 pages
```

---

## Installation & How to Run (VS Code / Terminal)

### 1. Open the Project in VS Code
Open the folder `amazon-review-intelligence` in VS Code and open the integrated terminal (`Ctrl + ~`).

### 2. Create a Virtual Environment (Recommended)
**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies & NLTK Corpora
```bash
pip install -r requirements.txt
python -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('omw-1.4')"
```

### 4. Run the Streamlit Web Application
```bash
streamlit run app.py
```
Then open the URL shown in your terminal (typically `http://localhost:8501`) in your browser.
- On the **Home Dashboard**, upload your own Amazon review CSV or click **Load Sample Dataset**.
- Navigate through the sidebar pages to explore the data, configure preprocessing, train/compare models, run live/batch predictions, and inspect Explainable AI weights.

### 5. Run Automated Tests
```bash
python -m pytest -v
```

### 6. Run the Jupyter / Google Colab Notebook
- **Locally in VS Code:** Open `notebooks/sentiment_analysis.ipynb` and select your Python kernel.
- **In Google Colab:** Upload `notebooks/sentiment_analysis.ipynb` to Google Colab and run cells top-to-bottom (it includes a `google.colab.files.upload()` prompt when run outside the local repo).

---

## Screenshots

> Add screenshots captured from your local Streamlit session into `assets/` (for example `assets/home_dashboard.png`, `assets/model_comparison.png`, `assets/live_prediction.png`, `assets/explainable_ai.png`) and reference them here.

---

## Future Improvements

- Add hyperparameter tuning (`GridSearchCV` / `RandomizedSearchCV`) with cross-validation inside the training tab.
- Support probability calibration (`CalibratedClassifierCV`) for Linear SVM when calibrated probabilities are desired.
- Integrate transformer-based embeddings (e.g., DistilBERT / RoBERTa) as an optional deep-learning benchmark alongside classical TF-IDF models.
- Add aspect-based sentiment extraction (e.g., shipping, battery, durability) for product-level diagnostics.
