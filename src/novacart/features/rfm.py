"""RFM (Recency, Frequency, Monetary) feature engineering - Unit 3, Session 25.

RFM is the workhorse of retention analytics: three behavioural dimensions that
capture almost all of the signal available in a transaction log.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _score(series: pd.Series, ascending: bool = True, bins: int = 5) -> pd.Series:
    """Quantile score from 1..bins, robust to ties and tiny cohorts."""
    ranked = series.rank(method="first", ascending=ascending)
    try:
        scored = pd.qcut(ranked, q=bins, labels=False, duplicates="drop")
    except ValueError:  # pragma: no cover - degenerate distribution
        return pd.Series(1, index=series.index)
    return (scored + 1).astype("Int64")


def add_rfm_features(frame: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Derive recency / frequency / monetary ratios from the customer base."""
    out = frame.copy()

    out["recency_days"] = (cutoff - out["last_order_ts"]).dt.days
    out["tenure_days"] = (cutoff - out["signup_date"]).dt.days
    out["days_since_first_order"] = (cutoff - out["first_order_ts"]).dt.days

    # Frequency and monetary rates are normalised by tenure so that a customer
    # acquired last month is not penalised against a two-year veteran.
    tenure_months = (out["tenure_days"].clip(lower=1) / 30.44)
    out["orders_per_month"] = out["orders_total"] / tenure_months
    out["revenue_per_month"] = out["revenue_total"] / tenure_months
    out["avg_days_between_orders"] = np.where(
        out["orders_total"] > 1,
        out["days_since_first_order"] / (out["orders_total"] - 1),
        out["days_since_first_order"],
    )
    out["return_rate"] = (out["returns_total"] / out["orders_total"].clip(lower=1)).clip(0, 1)

    # Ratio of recent to lifetime activity: a collapsing ratio is the single
    # strongest behavioural signal of disengagement.
    out["orders_90d_share"] = (out["orders_90d"] / out["orders_total"].clip(lower=1)).clip(0, 1)
    out["revenue_90d_share"] = (out["revenue_90d"] / out["revenue_total"].clip(lower=1)).clip(0, 1)

    out["recency_score"] = _score(out["recency_days"], ascending=False)
    out["frequency_score"] = _score(out["orders_total"], ascending=True)
    out["monetary_score"] = _score(out["revenue_total"], ascending=True)
    out["rfm_score"] = (
        out["recency_score"].astype(float)
        + out["frequency_score"].astype(float)
        + out["monetary_score"].astype(float)
    )

    out["rfm_segment"] = [
        rfm_segment(int(r), int(f), int(m))
        for r, f, m in zip(
            out["recency_score"].fillna(3),
            out["frequency_score"].fillna(3),
            out["monetary_score"].fillna(3),
        )
    ]
    return out


def rfm_segment(recency: int, frequency: int, monetary: int) -> str:
    """Map 1-5 R/F/M scores onto a human-readable segment."""
    if recency >= 4 and frequency >= 4 and monetary >= 4:
        return "Champions"
    if recency >= 3 and frequency >= 3:
        return "Loyal"
    if recency >= 4 and frequency <= 2:
        return "New / Promising"
    if recency <= 2 and frequency >= 3:
        return "At Risk"
    if recency <= 2 and frequency <= 2:
        return "Hibernating"
    return "Needs Attention"
