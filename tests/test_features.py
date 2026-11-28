"""Unit tests for feature engineering (Unit 3, Sessions 25-31)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from novacart.clean import CleaningLog, clean_tickets
from novacart.features.aggregate import cohort_retention, window_features
from novacart.features.build import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    SKEWED_FEATURES,
    compute_labels,
    feature_dictionary,
)
from novacart.features.datetime_features import add_calendar_features
from novacart.features.rfm import add_rfm_features, rfm_segment
from novacart.features.text_features import build_customer_documents, top_terms

CUTOFF = pd.Timestamp("2025-03-31")


def test_rfm_features_are_bounded_and_complete(customer_base):
    enriched = add_rfm_features(customer_base, CUTOFF)

    for column in ("recency_days", "tenure_days", "orders_per_month", "return_rate", "rfm_score", "rfm_segment"):
        assert column in enriched.columns

    assert enriched["return_rate"].between(0, 1).all()
    for score in ("recency_score", "frequency_score", "monetary_score"):
        assert enriched[score].between(1, 5).all()
    assert enriched["rfm_score"].between(3, 15).all()
    assert enriched["rfm_segment"].isin(
        {"Champions", "Loyal", "New / Promising", "At Risk", "Hibernating", "Needs Attention"}
    ).all()


def test_rfm_segment_rules():
    assert rfm_segment(5, 5, 5) == "Champions"
    assert rfm_segment(1, 4, 4) == "At Risk"
    assert rfm_segment(5, 1, 1) == "New / Promising"
    assert rfm_segment(1, 1, 1) == "Hibernating"


def test_window_features_never_read_beyond_the_cutoff(order_log):
    windows = window_features(order_log, CUTOFF)
    indexed = windows.set_index("customer_id")

    # C1 orders after the cutoff (2025-04-20) must not be counted.
    assert indexed.loc["C1", "orders_90d"] == 2
    assert indexed.loc["C1", "revenue_90d"] == 200.0
    # 2024-10-01 falls just outside the 180-day window; 2025-04-20 is future.
    assert indexed.loc["C1", "orders_180d"] == 3
    # C5 has a single historical order; the 30-day window is empty.
    assert indexed.loc["C5", "orders_30d"] == 0
    # Trend columns are finite and bounded in a sensible range.
    assert np.isfinite(windows["order_trend"]).all()


def test_labels_use_the_forward_window(order_log):
    labels = compute_labels(order_log, CUTOFF, window_days=90).set_index("customer_id")
    assert labels.loc["C1", "churned"] == 0  # bought on 2025-04-20
    assert labels.loc["C4", "churned"] == 0  # bought on 2025-05-01
    assert labels.loc["C2", "churned"] == 1  # silent after 2025-01-10
    assert labels.loc["C5", "churned"] == 1
    assert int(labels["churned"].sum()) == 4


def test_calendar_features_are_cyclical(customer_base):
    enriched = add_calendar_features(customer_base, "signup_date", CUTOFF)
    assert enriched["signup_month"].between(1, 12).all()
    assert enriched["signup_quarter"].between(1, 4).all()
    assert enriched["signup_is_weekend"].isin([0, 1]).all()
    assert enriched["signup_month_sin"].between(-1, 1).all()
    assert enriched["signup_month_cos"].between(-1, 1).all()
    assert enriched["tenure_days"].gt(0).all()


def test_support_text_is_collapsed_per_customer(raw_tickets):
    cleaned = clean_tickets(raw_tickets, CleaningLog())
    documents = build_customer_documents(cleaned)
    assert documents["customer_id"].is_unique
    assert documents["ticket_word_count"].sum() > 0
    terms = top_terms(documents["ticket_text"], k=5)
    assert not terms.empty
    assert {"term", "weight"} <= set(terms.columns)


def test_feature_dictionary_covers_every_feature():
    dictionary = feature_dictionary()
    assert set(dictionary["feature"]) == set(ALL_FEATURES)
    assert dictionary["description"].str.len().gt(0).all()
    assert len(NUMERIC_FEATURES) + len(SKEWED_FEATURES) + len(CATEGORICAL_FEATURES) <= len(ALL_FEATURES)


def test_no_leakage_columns_in_the_feature_list():
    forbidden = {"last_contact_outcome", "account_status", "cancellation_reason", "churned", "customer_id"}
    assert forbidden.isdisjoint(ALL_FEATURES)


def test_cohort_retention_is_a_percentage(order_log):
    table = cohort_retention(order_log, CUTOFF)
    assert not table.empty
    assert table["retention_pct"].between(0, 100).all()
    assert {"cohort", "month_index", "active", "cohort_size"} <= set(table.columns)
