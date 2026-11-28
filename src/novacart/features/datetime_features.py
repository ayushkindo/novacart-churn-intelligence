"""Calendar and tenure features - Unit 3, Session 29."""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_calendar_features(
    frame: pd.DataFrame,
    date_column: str = "signup_date",
    cutoff: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Extract cyclical calendar parts from a signup date.

    Raw month numbers are misleading for models (December is not "12x" January),
    so the month is also encoded as sine/cosine pairs on a 12-period cycle.
    """
    out = frame.copy()
    dates = pd.to_datetime(out[date_column])

    out["signup_month"] = dates.dt.month.astype("Int64")
    out["signup_quarter"] = dates.dt.quarter.astype("Int64")
    out["signup_dayofweek"] = dates.dt.dayofweek.astype("Int64")
    out["signup_is_weekend"] = dates.dt.dayofweek.isin([5, 6]).astype(int)
    out["signup_year"] = dates.dt.year.astype("Int64")
    out["signup_month_sin"] = np.sin(2 * np.pi * dates.dt.month / 12)
    out["signup_month_cos"] = np.cos(2 * np.pi * dates.dt.month / 12)

    if cutoff is not None:
        out["tenure_days"] = (pd.Timestamp(cutoff) - dates).dt.days
        out["tenure_years"] = (out["tenure_days"] / 365.25).round(3)
    return out


def add_order_calendar_features(orders: pd.DataFrame) -> pd.DataFrame:
    """Calendar attributes of the transaction log itself (seasonality signals)."""
    out = orders.copy()
    ts = pd.to_datetime(out["order_ts"])
    out["order_month"] = ts.dt.month
    out["order_dayofweek"] = ts.dt.dayofweek
    out["order_is_weekend"] = ts.dt.dayofweek.isin([5, 6]).astype(int)
    out["order_hour"] = ts.dt.hour
    return out
