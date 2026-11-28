"""Windowed and trend aggregates - Unit 3, Session 30.

Rolling windows answer the question RFM cannot: *is activity accelerating or
decaying?* A customer with 12 lifetime orders and 0 in the last 90 days looks
identical to a dormant customer under a lifetime-only view.
"""

from __future__ import annotations

import pandas as pd

WINDOWS = (30, 60, 90, 180)


def window_features(orders: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Per-customer order counts, spend and trend ratios up to ``cutoff``."""
    cutoff = pd.Timestamp(cutoff)
    history = orders[orders["order_ts"] <= cutoff].copy()
    sales = history[history["is_refund"] == 0].copy()

    index = history.groupby("customer_id").size().index
    features = pd.DataFrame(index=index)

    for days in WINDOWS:
        start = cutoff - pd.Timedelta(days=days)
        recent = sales[sales["order_ts"] >= start]
        features[f"orders_{days}d"] = recent.groupby("customer_id").size()
        features[f"revenue_{days}d"] = recent.groupby("customer_id")["gross_amount"].sum().round(2)

    features = features.reindex(index).fillna(0.0)

    # Prior-period comparison (90d vs the 90d before that).
    features["orders_prev_90d"] = features["orders_180d"] - features["orders_90d"]
    features["revenue_prev_90d"] = features["revenue_180d"] - features["revenue_90d"]
    features["order_trend"] = (
        (features["orders_90d"] - features["orders_prev_90d"]) / (features["orders_prev_90d"] + 1)
    ).round(3)
    features["revenue_trend"] = (
        (features["revenue_90d"] - features["revenue_prev_90d"]) / (features["revenue_prev_90d"] + 1)
    ).round(3)

    grouped = sales.groupby("customer_id")
    features["avg_items"] = grouped["quantity"].mean().round(3)
    features["avg_shipping_days_window"] = grouped["shipping_days"].mean().round(2)
    features["unique_categories"] = grouped["category"].nunique()

    weekend = sales.assign(is_weekend=sales["order_ts"].dt.dayofweek.isin([5, 6]).astype(float))
    features["weekend_order_share"] = weekend.groupby("customer_id")["is_weekend"].mean().round(3)

    # Gaps between consecutive orders (a widening gap precedes churn).
    ordered = sales.sort_values(["customer_id", "order_ts"])
    gaps = ordered.groupby("customer_id")["order_ts"].diff().dt.days
    ordered = ordered.assign(gap_days=gaps)
    features["max_order_gap_days"] = ordered.groupby("customer_id")["gap_days"].max()
    features["median_order_gap_days"] = ordered.groupby("customer_id")["gap_days"].median()

    features = features.reindex(index).fillna(0.0).reset_index()
    return features


def cohort_retention(orders: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Monthly signup cohorts x months-since-signup activity matrix.

    Used by the dashboard to show whether newer cohorts retain better.
    """
    sales = orders[(orders["is_refund"] == 0) & (orders["order_ts"] <= cutoff)].copy()
    sales["order_month"] = sales["order_ts"].dt.to_period("M")
    customers = sales[["customer_id"]].drop_duplicates()
    first_seen = sales.groupby("customer_id")["order_month"].min().rename("cohort")
    customers = customers.merge(first_seen, on="customer_id")

    merged = sales.merge(customers, on="customer_id")
    merged["month_index"] = (
        (merged["order_month"].dt.year - merged["cohort"].dt.year) * 12
        + (merged["order_month"].dt.month - merged["cohort"].dt.month)
    )
    sizes = customers.groupby("cohort")["customer_id"].nunique().rename("cohort_size")
    active = merged.groupby(["cohort", "month_index"])["customer_id"].nunique().rename("active")

    table = active.reset_index().merge(sizes.reset_index(), on="cohort")

    # A complete grid is essential: months with no activity must appear as 0%,
    # otherwise the average retention curve is biased upwards (the busiest
    # cohorts are the only ones represented in later months).
    max_month = int(table["month_index"].max()) if len(table) else 0
    grid = pd.MultiIndex.from_product(
        [sizes.index, range(max_month + 1)], names=["cohort", "month_index"]
    ).to_frame(index=False)
    table = grid.merge(table, on=["cohort", "month_index"], how="left")
    table["cohort_size"] = table["cohort_size"].fillna(table["cohort"].map(sizes))
    table[["active", "cohort_size"]] = table[["active", "cohort_size"]].fillna(0)
    table["retention_pct"] = (100 * table["active"] / table["cohort_size"].replace(0, pd.NA)).fillna(0).round(1)
    return table
