"""Text feature engineering - Unit 3, Session 31.

Support notes are short, noisy and highly informative: an angry ticket is an
early warning. The vectoriser itself lives inside the scikit-learn pipeline
(see ``pipelines.py``) so that the vocabulary is learned on training folds only
and never leaks into validation data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from ..logging_utils import get_logger

LOGGER = get_logger(__name__)


def build_customer_documents(tickets: pd.DataFrame) -> pd.DataFrame:
    """Collapse all of a customer's ticket notes into one document."""
    ordered = tickets.sort_values("created_at")
    documents = (
        ordered.groupby("customer_id")["notes"]
        .apply(lambda values: " ".join(str(v) for v in values if isinstance(v, str) and v.strip()))
        .rename("ticket_text")
        .reset_index()
    )
    documents["ticket_word_count"] = documents["ticket_text"].str.split().str.len().fillna(0).astype(int)
    return documents


def make_vectorizer(max_features: int = 250, min_df: int = 5) -> TfidfVectorizer:
    """A conservative TF-IDF configuration for short support notes."""
    return TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),
        min_df=min_df,
        max_df=0.9,
        sublinear_tf=True,
        stop_words="english",
        strip_accents="unicode",
        lowercase=True,
    )


def top_terms(documents: pd.Series, k: int = 25, ngram_range: tuple[int, int] = (1, 1)) -> pd.DataFrame:
    """Most heavily weighted terms across the corpus (for EDA, not modelling)."""
    corpus = [doc for doc in documents.fillna("").tolist() if doc.strip()]
    if not corpus:
        return pd.DataFrame(columns=["term", "weight"])
    # Tiny corpora (unit tests, very small tenants) need min_df=1 or the
    # vocabulary is pruned to nothing.
    vectorizer = TfidfVectorizer(
        ngram_range=ngram_range,
        stop_words="english",
        min_df=1 if len(corpus) < 10 else 2,
        sublinear_tf=True,
    )
    matrix = vectorizer.fit_transform(corpus)
    weights = np.asarray(matrix.mean(axis=0)).ravel()
    frame = pd.DataFrame({"term": vectorizer.get_feature_names_out(), "weight": weights})
    return frame.sort_values("weight", ascending=False).head(k).reset_index(drop=True)


def terms_by_outcome(documents: pd.Series, labels: pd.Series, k: int = 15) -> pd.DataFrame:
    """Compare term weights for churned vs retained customers."""
    churned = top_terms(documents[labels == 1], k=k)
    retained = top_terms(documents[labels == 0], k=k)
    churned["group"] = "churned"
    retained["group"] = "retained"
    return pd.concat([churned, retained], ignore_index=True)
