"""Assemble the ML-ready modelling dataset - the heart of Unit 3.

Pipeline
--------
``customer_base`` (SQL aggregates)  ->  RFM  ->  calendar  ->  rolling windows
->  support-text documents  ->  label  ->  leakage guard  ->  parquet

The label is **forward looking**: features use events up to ``cutoff_date`` and
the label observes the following 90 days. That ordering is the difference
between a usable model and a leaked one.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ..config import Config, load_config
from ..logging_utils import banner, get_logger
from ..warehouse import read_customer_base
from .aggregate import window_features
from .datetime_features import add_calendar_features
from .rfm import add_rfm_features
from .text_features import build_customer_documents

LOGGER = get_logger(__name__)

TEXT_FEATURE = "ticket_text"

SKEWED_FEATURES = [
    "revenue_total",
    "revenue_per_month",
    "avg_order_value",
    "revenue_30d",
    "revenue_90d",
    "revenue_180d",
]

NUMERIC_FEATURES = [
    "recency_days",
    "tenure_days",
    "orders_total",
    "orders_per_month",
    "avg_days_between_orders",
    "return_rate",
    "orders_30d",
    "orders_60d",
    "orders_90d",
    "orders_180d",
    "orders_prev_90d",
    "order_trend",
    "revenue_prev_90d",
    "revenue_trend",
    "orders_90d_share",
    "revenue_90d_share",
    "categories_bought",
    "unique_categories",
    "avg_items",
    "avg_discount_pct",
    "avg_shipping_days",
    "weekend_order_share",
    "max_order_gap_days",
    "median_order_gap_days",
    "tickets_total",
    "tickets_per_year",
    "avg_sentiment",
    "avg_resolution_hours",
    "days_since_last_ticket",
    "age",
    "rfm_score",
    "signup_month_sin",
    "signup_month_cos",
    "signup_dayofweek",
]

BINARY_FEATURES = [
    "marketing_opt_in",
    "signup_is_weekend",
    "bought_last_30d",
]

CATEGORICAL_FEATURES = [
    "city",
    "region",
    "acquisition_channel",
    "loyalty_tier",
    "email_domain",
    "rfm_segment",
    "signup_month",
    "signup_quarter",
]

FEATURE_GROUPS = {
    "numeric": NUMERIC_FEATURES,
    "skewed": SKEWED_FEATURES,
    "binary": BINARY_FEATURES,
    "categorical": CATEGORICAL_FEATURES,
    "text": [TEXT_FEATURE],
}

ALL_FEATURES = (
    NUMERIC_FEATURES + SKEWED_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES + [TEXT_FEATURE]
)


def compute_labels(
    orders: pd.DataFrame,
    cutoff: pd.Timestamp,
    window_days: int = 90,
) -> pd.DataFrame:
    """Label a customer ``churned`` if they buy nothing in the forward window.

    Only customers who were active *before* the cutoff are eligible, otherwise
    sign-ups who never converted would be mislabelled as churn.
    """
    cutoff = pd.Timestamp(cutoff)
    window_end = cutoff + pd.Timedelta(days=window_days)

    active_before = orders.loc[orders["order_ts"] <= cutoff, "customer_id"].unique()
    bought_after = set(
        orders.loc[
            (orders["order_ts"] > cutoff) & (orders["order_ts"] <= window_end), "customer_id"
        ]
    )
    labels = pd.DataFrame({"customer_id": active_before})
    labels["churned"] = (~labels["customer_id"].isin(bought_after)).astype(int)
    return labels


def build_modeling_dataset(
    cfg: Config | None = None,
    save: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(dataset, feature_dictionary)`` and optionally persist them."""
    cfg = cfg or load_config()
    cutoff = pd.Timestamp(cfg.cutoff_date)
    window = int(cfg.get("project.label_window_days", 90))
    min_tenure = int(cfg.get("project.min_tenure_days", 180))

    banner(LOGGER, "Building the modelling dataset")
    interim = cfg.path("interim")
    orders = pd.read_parquet(interim / "orders_clean.parquet")
    tickets = pd.read_parquet(interim / "support_tickets_clean.parquet")
    base = read_customer_base(cfg)

    # The SQL table and the pandas window function compute some of the same
    # aggregates. The window features are authoritative (they cover 60d/180d
    # too), so drop the duplicates before merging.
    windows = window_features(orders, cutoff)
    overlapping = [column for column in windows.columns if column != "customer_id"]
    base = base.drop(columns=[column for column in overlapping if column in base.columns])

    frame = base.merge(windows, on="customer_id", how="left")
    frame = add_rfm_features(frame, cutoff)
    frame = add_calendar_features(frame, "signup_date", cutoff)

    documents = build_customer_documents(tickets)
    frame = frame.merge(documents, on="customer_id", how="left")
    frame["ticket_text"] = frame["ticket_text"].fillna("")
    frame["ticket_word_count"] = frame["ticket_word_count"].fillna(0).astype(int)

    # Support-recency and ticket frequency.
    frame["days_since_last_ticket"] = (cutoff - frame["last_ticket_at"]).dt.days.fillna(999)
    frame["tickets_per_year"] = (
        frame["tickets_total"] / (frame["tenure_days"].clip(lower=1) / 365.25)
    ).round(3)
    frame["bought_last_30d"] = (frame["orders_30d"] > 0).astype(int)

    labels = compute_labels(orders, cutoff, window)
    frame = frame.merge(labels, on="customer_id", how="inner")

    # Cohort: activated customers with enough history to judge.
    before = len(frame)
    frame = frame[(frame["orders_total"] > 0) & (frame["tenure_days"] >= min_tenure)].copy()
    LOGGER.info("cohort filter: %d -> %d customers (activated, tenure >= %d days)", before, len(frame), min_tenure)

    # Leakage guard: post-outcome CRM fields must never reach the feature matrix.
    leaked = [column for column in cfg.leakage_columns if column in frame.columns]
    if leaked:
        LOGGER.info("dropping leakage columns: %s", ", ".join(leaked))
    frame = frame.drop(columns=leaked, errors="ignore")

    missing = [column for column in ALL_FEATURES if column not in frame.columns]
    if missing:
        raise ValueError(f"Feature engineering did not produce: {missing}")

    frame = frame.sort_values("customer_id").reset_index(drop=True)
    frame["churned"] = frame["churned"].astype(int)

    LOGGER.info(
        "modelling dataset: %d rows x %d columns | churn rate %.2f%%",
        len(frame),
        frame.shape[1],
        100 * frame["churned"].mean(),
    )

    dictionary = feature_dictionary()
    if save:
        processed = cfg.path("processed", create=True)
        frame.to_parquet(processed / "modeling_dataset.parquet", index=False)
        dictionary.to_csv(processed / "feature_dictionary.csv", index=False)
        summary = {
            "rows": int(len(frame)),
            "features": len(ALL_FEATURES),
            "churn_rate_pct": round(100 * float(frame["churned"].mean()), 2),
            "churn_count": int(frame["churned"].sum()),
            "retained_count": int((1 - frame["churned"]).sum()),
            "cutoff_date": str(cutoff.date()),
            "label_window_days": window,
        }
        (processed / "label_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        LOGGER.info("wrote modeling_dataset.parquet, feature_dictionary.csv, label_summary.json")

    return frame, dictionary


def feature_dictionary() -> pd.DataFrame:
    """Human-readable description of every model input."""
    descriptions = {
        "recency_days": "Days since the customer's last order (as of cutoff).",
        "tenure_days": "Days between signup and the cutoff.",
        "orders_total": "Lifetime order count.",
        "orders_per_month": "Order frequency normalised by tenure.",
        "avg_days_between_orders": "Mean spacing between consecutive orders.",
        "return_rate": "Share of orders returned.",
        "orders_30d": "Orders in the last 30 days.",
        "orders_60d": "Orders in the last 60 days.",
        "orders_90d": "Orders in the last 90 days.",
        "orders_180d": "Orders in the last 180 days.",
        "orders_prev_90d": "Orders in the 90 days before the last 90.",
        "order_trend": "(orders_90d - orders_prev_90d) / (orders_prev_90d + 1).",
        "revenue_prev_90d": "Revenue in the previous 90-day window.",
        "revenue_trend": "Relative change in 90-day revenue vs the prior window.",
        "orders_90d_share": "Share of lifetime orders placed in the last 90 days.",
        "revenue_90d_share": "Share of lifetime revenue earned in the last 90 days.",
        "categories_bought": "Distinct product categories purchased.",
        "unique_categories": "Distinct categories in the retained window.",
        "avg_items": "Mean items per order.",
        "avg_discount_pct": "Average discount applied.",
        "avg_shipping_days": "Average delivery time.",
        "weekend_order_share": "Share of orders placed at the weekend.",
        "max_order_gap_days": "Longest gap between two orders.",
        "median_order_gap_days": "Median gap between orders.",
        "tickets_total": "Support tickets raised.",
        "tickets_per_year": "Support tickets normalised by tenure.",
        "avg_sentiment": "Mean ticket sentiment (-1 to 1).",
        "avg_resolution_hours": "Mean ticket resolution time.",
        "days_since_last_ticket": "Days since the most recent ticket (999 = never).",
        "age": "Customer age.",
        "rfm_score": "Sum of R + F + M quintile scores (3-15).",
        "signup_month_sin": "Cyclical encoding of signup month (sine).",
        "signup_month_cos": "Cyclical encoding of signup month (cosine).",
        "signup_dayofweek": "Day of week of signup (0=Monday).",
        "revenue_total": "Lifetime net revenue (log-transformed in the pipeline).",
        "revenue_per_month": "Revenue normalised by tenure (log-transformed).",
        "avg_order_value": "Mean order value (log-transformed).",
        "revenue_30d": "Revenue in the last 30 days (log-transformed).",
        "revenue_90d": "Revenue in the last 90 days (log-transformed).",
        "revenue_180d": "Revenue in the last 180 days (log-transformed).",
        "marketing_opt_in": "Whether the customer opted into marketing.",
        "signup_is_weekend": "Signup on a Saturday/Sunday.",
        "bought_last_30d": "At least one order in the last 30 days.",
        "city": "Customer city.",
        "region": "Customer region.",
        "acquisition_channel": "Marketing channel that acquired the customer.",
        "loyalty_tier": "Loyalty programme tier.",
        "email_domain": "E-mail provider (a weak proxy for customer type).",
        "rfm_segment": "Rule-based RFM segment label.",
        "signup_month": "Calendar month of signup.",
        "signup_quarter": "Calendar quarter of signup.",
        TEXT_FEATURE: "Concatenated support-ticket notes (TF-IDF, 1-2 grams).",
    }

    rows = []
    for group, columns in FEATURE_GROUPS.items():
        for column in columns:
            rows.append(
                {
                    "feature": column,
                    "group": group,
                    "description": descriptions.get(column, ""),
                }
            )
    return pd.DataFrame(rows)
