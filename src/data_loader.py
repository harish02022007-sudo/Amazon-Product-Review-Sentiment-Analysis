"""Dataset loading, flexible column mapping, validation, and cleaning utilities.

This module handles CSV ingestion for Amazon product reviews with varying
schemas, cleans missing/duplicate/invalid records, maps star ratings or
validated existing sentiment columns into standardized sentiment labels,
and reports exact data-cleaning statistics.
"""

from __future__ import annotations

import io
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd


STANDARD_SENTIMENTS = {"positive", "negative", "neutral"}
SENTIMENT_ALIAS_MAP = {
    "positive": "Positive",
    "pos": "Positive",
    "negative": "Negative",
    "neg": "Negative",
    "neutral": "Neutral",
    "neu": "Neutral",
}

COLUMN_CANDIDATES: Dict[str, List[str]] = {
    "review_text": [
        "review_text",
        "reviewtext",
        "text",
        "review_body",
        "body",
        "review",
        "comment",
        "comments",
        "content",
        "reviews.text",
        "feedback",
    ],
    "review_header": [
        "review_header",
        "review_title",
        "summary",
        "title",
        "headline",
        "reviews.title",
        "header",
    ],
    "rating": [
        "rating",
        "ratings",
        "overall",
        "stars",
        "star_rating",
        "score",
        "reviews.rating",
    ],
    "sentiment_label": [
        "sentiment",
        "sentiment_label",
        "label",
        "polarity",
        "target",
    ],
    "product_name": [
        "product_name",
        "product",
        "item_name",
        "product_title",
        "asin",
        "name",
    ],
    "product_category": [
        "product_category",
        "category",
        "department",
        "main_category",
        "sub_category",
    ],
    "date": [
        "date",
        "review_date",
        "reviewtime",
        "timestamp",
        "created_at",
        "reviews.date",
        "time",
    ],
    "unique_id": [
        "unique_id",
        "id",
        "review_id",
        "record_id",
    ],
}


@dataclass
class ColumnMapping:
    """Column mapping selected by the user or auto-detected from CSV headers."""

    review_text: str
    rating: Optional[str] = None
    review_header: Optional[str] = None
    sentiment_label: Optional[str] = None
    product_name: Optional[str] = None
    product_category: Optional[str] = None
    date: Optional[str] = None
    unique_id: Optional[str] = None
    combine_header_and_text: bool = False


@dataclass
class DataCleaningReport:
    """Audit trail of every cleaning and filtering operation performed."""

    raw_rows: int = 0
    missing_text_removed: int = 0
    empty_text_removed: int = 0
    duplicates_removed: int = 0
    invalid_ratings_removed: int = 0
    invalid_sentiment_labels_removed: int = 0
    neutral_excluded: int = 0
    final_rows: int = 0
    label_source: str = "rating"
    date_valid_rows: int = 0
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable summary dictionary."""
        return {
            "raw_rows": self.raw_rows,
            "missing_text_removed": self.missing_text_removed,
            "empty_text_removed": self.empty_text_removed,
            "duplicates_removed": self.duplicates_removed,
            "invalid_ratings_removed": self.invalid_ratings_removed,
            "invalid_sentiment_labels_removed": self.invalid_sentiment_labels_removed,
            "neutral_excluded": self.neutral_excluded,
            "final_rows": self.final_rows,
            "label_source": self.label_source,
            "date_valid_rows": self.date_valid_rows,
            "warnings": list(self.warnings),
        }


def load_csv_file(
    source: Union[str, Path, BinaryIO, io.BytesIO],
    max_rows: Optional[int] = None,
) -> pd.DataFrame:
    """Load a CSV dataset with robust encoding fallbacks.

    Parameters
    ----------
    source:
        File path or binary file-like object (such as a Streamlit UploadedFile).
    max_rows:
        Optional cap on the number of rows to read.

    Returns
    -------
    pd.DataFrame
        Loaded DataFrame.

    Raises
    ------
    ValueError
        If the CSV is empty, unreadable, or has no columns.
    """
    encodings = ("utf-8", "utf-8-sig", "cp1252", "latin-1")
    last_error: Optional[Exception] = None

    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")
        raw_bytes = path.read_bytes()
    else:
        if hasattr(source, "seek"):
            source.seek(0)
        raw_content = source.read()
        raw_bytes = (
            raw_content.encode("utf-8")
            if isinstance(raw_content, str)
            else raw_content
        )

    if not raw_bytes or not raw_bytes.strip():
        raise ValueError("The uploaded CSV file is empty.")

    for enc in encodings:
        try:
            buffer = io.BytesIO(raw_bytes)
            df = pd.read_csv(buffer, encoding=enc, nrows=max_rows)
            if df.empty or len(df.columns) == 0:
                raise ValueError("The CSV file contains headers or no data rows.")
            # Clean column names of stray surrounding whitespace
            df.columns = [str(col).strip() for col in df.columns]
            return df
        except UnicodeDecodeError as exc:
            last_error = exc
        except pd.errors.EmptyDataError as exc:
            raise ValueError("The CSV file has no parsable columns or rows.") from exc
        except pd.errors.ParserError as exc:
            raise ValueError(f"Malformed CSV format: {exc}") from exc

    raise ValueError(
        f"Unable to decode CSV file using supported encodings ({', '.join(encodings)}): {last_error}"
    )


def detect_column_suggestions(df: pd.DataFrame) -> Dict[str, Optional[str]]:
    """Suggest best-matching dataset columns for each logical field."""
    col_lookup = {col.lower().strip(): col for col in df.columns}
    suggestions: Dict[str, Optional[str]] = {}
    used_cols = set()

    for field_name, candidates in COLUMN_CANDIDATES.items():
        matched: Optional[str] = None
        for candidate in candidates:
            if candidate in col_lookup and col_lookup[candidate] not in used_cols:
                matched = col_lookup[candidate]
                break
        if matched is None:
            for candidate in candidates:
                for lower_col, orig_col in col_lookup.items():
                    if orig_col in used_cols:
                        continue
                    if candidate in lower_col:
                        matched = orig_col
                        break
                if matched is not None:
                    break
        suggestions[field_name] = matched
        if matched is not None:
            used_cols.add(matched)

    return suggestions


def normalize_raw_text(text: Any) -> str:
    """Normalize unicode characters and whitespace without altering sentiment."""
    if pd.isna(text):
        return ""
    value = unicodedata.normalize("NFKC", str(text))
    value = re.sub(r"\s+", " ", value).strip()
    return value


def parse_rating_value(value: Any) -> Optional[float]:
    """Parse a rating cell such as `5`, `4.0`, or `'5.0 out of 5 stars'`."""
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float, np.integer, np.floating)):
        num = float(value)
        return num if 1.0 <= num <= 5.0 else np.nan

    text = str(value).strip()
    if not text:
        return np.nan
    match = re.search(r"^\s*([0-9]+(?:\.[0-9]+)?)", text)
    if not match:
        return np.nan
    num = float(match.group(1))
    return num if 1.0 <= num <= 5.0 else np.nan


def map_rating_to_sentiment(rating: float) -> str:
    """Convert numeric star rating (1-5) into Negative, Neutral, or Positive."""
    if rating <= 2.0:
        return "Negative"
    if rating < 4.0:
        return "Neutral"
    return "Positive"


def validate_sentiment_column(series: pd.Series) -> Tuple[bool, Dict[str, Any]]:
    """Validate whether an existing column contains recognizable sentiment labels.

    Returns
    -------
    tuple[bool, dict]
        (is_valid, details) where details lists valid/invalid values found.
    """
    non_null = series.dropna().astype(str).str.strip()
    if non_null.empty:
        return False, {"reason": "Selected sentiment column has no non-empty values.", "invalid_values": []}

    normalized = non_null.str.lower()
    valid_mask = normalized.isin(SENTIMENT_ALIAS_MAP.keys())
    invalid_values = sorted(non_null[~valid_mask].unique().tolist())
    valid_ratio = float(valid_mask.mean())
    unique_mapped = sorted(normalized[valid_mask].map(SENTIMENT_ALIAS_MAP).unique().tolist())

    is_valid = valid_ratio >= 0.8 and len(unique_mapped) >= 2
    details = {
        "valid_ratio": round(valid_ratio, 4),
        "valid_classes": unique_mapped,
        "invalid_values": invalid_values[:15],
        "invalid_count": int((~valid_mask).sum()),
    }
    if not is_valid:
        details["reason"] = (
            "Sentiment column must contain at least two standard classes "
            "(Positive/Negative/Neutral or Pos/Neg/Neu) for at least 80% of rows."
        )
    return is_valid, details


def prepare_dataset(
    df: pd.DataFrame,
    mapping: ColumnMapping,
    use_existing_sentiment: bool = False,
    exclude_neutral: bool = True,
    deduplicate_reviews: bool = True,
) -> Tuple[pd.DataFrame, DataCleaningReport]:
    """Validate, clean, and standardize a raw review DataFrame.

    Canonical columns added to the returned DataFrame:
    - `Review_Text_Raw`: normalized review text (optionally combined with header)
    - `Review_Header`: optional header text
    - `Rating`: numeric star rating in [1, 5] (if rating column provided)
    - `Sentiment`: standardized label in {'Positive', 'Negative', 'Neutral'}
    - `Product_Name`: product name (defaults to 'Unspecified Product' if missing)
    - `Product_Category`: product category (defaults to 'Uncategorized' if missing)
    - `Date`: parsed datetime (NaT if unavailable)
    - `Unique_ID`: identifier string
    """
    if mapping.review_text not in df.columns:
        raise ValueError(f"Selected review text column '{mapping.review_text}' does not exist in dataset.")
    if not use_existing_sentiment and (not mapping.rating or mapping.rating not in df.columns):
        raise ValueError("A valid Rating column is required when not using an existing sentiment column.")
    if use_existing_sentiment and (not mapping.sentiment_label or mapping.sentiment_label not in df.columns):
        raise ValueError("A valid existing Sentiment column must be selected.")

    report = DataCleaningReport(raw_rows=len(df))
    work = df.copy()

    # 1. Handle missing and empty review text
    missing_mask = work[mapping.review_text].isna()
    report.missing_text_removed = int(missing_mask.sum())
    work = work[~missing_mask].copy()

    work["_clean_body"] = work[mapping.review_text].map(normalize_raw_text)
    empty_mask = work["_clean_body"].str.len() == 0
    report.empty_text_removed = int(empty_mask.sum())
    work = work[~empty_mask].copy()

    # Optional review header combination
    if mapping.review_header and mapping.review_header in work.columns:
        work["Review_Header"] = work[mapping.review_header].map(normalize_raw_text)
        if mapping.combine_header_and_text:
            work["Review_Text_Raw"] = np.where(
                work["Review_Header"].str.len() > 0,
                work["Review_Header"] + ". " + work["_clean_body"],
                work["_clean_body"],
            )
        else:
            work["Review_Text_Raw"] = work["_clean_body"]
    else:
        work["Review_Header"] = ""
        work["Review_Text_Raw"] = work["_clean_body"]

    # 2. Deduplicate based on lowercased normalized review text to prevent train/test leakage
    if deduplicate_reviews:
        dedup_key = work["Review_Text_Raw"].str.lower().str.strip()
        before_dedup = len(work)
        work = work.loc[~dedup_key.duplicated(keep="first")].copy()
        report.duplicates_removed = before_dedup - len(work)

    # 3. Parse Ratings (always parse if available for EDA metrics)
    if mapping.rating and mapping.rating in work.columns:
        work["Rating"] = work[mapping.rating].map(parse_rating_value)
    else:
        work["Rating"] = np.nan

    # 4. Derive or validate Sentiment labels
    if use_existing_sentiment and mapping.sentiment_label:
        report.label_source = "existing_column"
        is_valid, details = validate_sentiment_column(work[mapping.sentiment_label])
        if not is_valid:
            raise ValueError(
                f"Existing sentiment column '{mapping.sentiment_label}' failed validation: "
                f"{details.get('reason', 'Invalid values')} "
                f"(sample invalid values: {details.get('invalid_values', [])})"
            )
        mapped = (
            work[mapping.sentiment_label]
            .astype(str)
            .str.strip()
            .str.lower()
            .map(SENTIMENT_ALIAS_MAP)
        )
        invalid_label_mask = mapped.isna()
        report.invalid_sentiment_labels_removed = int(invalid_label_mask.sum())
        work = work[~invalid_label_mask].copy()
        work["Sentiment"] = mapped[~invalid_label_mask].values
        if report.invalid_sentiment_labels_removed > 0:
            report.warnings.append(
                f"Removed {report.invalid_sentiment_labels_removed} rows with unrecognized sentiment labels."
            )
    else:
        report.label_source = "rating"
        invalid_rating_mask = work["Rating"].isna()
        report.invalid_ratings_removed = int(invalid_rating_mask.sum())
        work = work[~invalid_rating_mask].copy()
        work["Sentiment"] = work["Rating"].map(map_rating_to_sentiment)

    # 5. Exclude neutral reviews if requested for binary classification
    if exclude_neutral:
        neutral_mask = work["Sentiment"] == "Neutral"
        report.neutral_excluded = int(neutral_mask.sum())
        work = work[~neutral_mask].copy()

    # 6. Standardize optional metadata columns gracefully
    if mapping.product_name and mapping.product_name in work.columns:
        work["Product_Name"] = (
            work[mapping.product_name]
            .fillna("Unspecified Product")
            .astype(str)
            .str.strip()
            .replace("", "Unspecified Product")
        )
    else:
        work["Product_Name"] = "Unspecified Product"

    if mapping.product_category and mapping.product_category in work.columns:
        work["Product_Category"] = (
            work[mapping.product_category]
            .fillna("Uncategorized")
            .astype(str)
            .str.strip()
            .replace("", "Uncategorized")
        )
    else:
        work["Product_Category"] = "Uncategorized"

    if mapping.date and mapping.date in work.columns:
        work["Date"] = pd.to_datetime(work[mapping.date], errors="coerce")
        report.date_valid_rows = int(work["Date"].notna().sum())
        if report.date_valid_rows == 0:
            report.warnings.append(
                f"Date column '{mapping.date}' did not contain parsable dates; monthly trend charts will be hidden."
            )
    else:
        work["Date"] = pd.NaT

    if mapping.unique_id and mapping.unique_id in work.columns:
        work["Unique_ID"] = work[mapping.unique_id].astype(str)
    else:
        work["Unique_ID"] = [f"REV-{i + 1:05d}" for i in range(len(work))]

    work = work.drop(columns=["_clean_body"]).reset_index(drop=True)
    report.final_rows = len(work)

    if report.final_rows == 0:
        raise ValueError("No valid reviews remained after cleaning and filtering.")

    return work, report


def compute_dataset_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute real summary statistics from a cleaned review DataFrame."""
    total = len(df)
    counts = df["Sentiment"].value_counts().to_dict() if "Sentiment" in df.columns else {}
    pos = int(counts.get("Positive", 0))
    neg = int(counts.get("Negative", 0))
    neu = int(counts.get("Neutral", 0))

    avg_rating = float(df["Rating"].dropna().mean()) if "Rating" in df.columns and df["Rating"].notna().any() else None
    rating_dist = (
        df["Rating"].dropna().round().astype(int).value_counts().sort_index().to_dict()
        if "Rating" in df.columns and df["Rating"].notna().any()
        else {}
    )

    return {
        "total_reviews": total,
        "positive_reviews": pos,
        "negative_reviews": neg,
        "neutral_reviews": neu,
        "positive_pct": round((pos / total) * 100, 2) if total else 0.0,
        "negative_pct": round((neg / total) * 100, 2) if total else 0.0,
        "neutral_pct": round((neu / total) * 100, 2) if total else 0.0,
        "average_rating": round(avg_rating, 2) if avg_rating is not None else None,
        "rating_distribution": rating_dist,
        "has_categories": bool(
            "Product_Category" in df.columns
            and df["Product_Category"].nunique() > 1
        ),
        "has_dates": bool("Date" in df.columns and df["Date"].notna().any()),
    }
