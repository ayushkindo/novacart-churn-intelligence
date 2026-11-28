"""Shared pytest fixtures: tiny, deterministic frames that mirror the real schema."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from novacart.config import load_config


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture
def raw_customers() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "customer_id": ["C1", "C2", "C2", "C3", "C4"],
            "first_name": ["  ada ", "GRACE", "Grace", "alan", "Edsger"],
            "last_name": ["Lovelace", "Hopper", "Hopper", "Turing", "Dijkstra"],
            "email": ["ADA@Example.com", "grace@nav.com", "grace@nav.com", "not-an-email", "edsger@nav.com"],
            "signup_date": ["2024-01-05", "05/02/2024", "05/02/2024", "07 Mar 2024", "2024-04-01 09:30:00"],
            "city": ["  pune ", "Mumbai", "Mumbai", "Delhi", "Pune"],
            "region": ["west", "west", "west", "north", "west"],
            "age": [34, 999, 999, 41, -3],
            "acquisition_channel": ["paid_search", "Organic Search", "organic search", "social", "referral"],
            "loyalty_tier": ["gold", "SILVER", "silver", "bronze", "platinum"],
            "marketing_opt_in": ["yes", "N", "n", "1", "maybe"],
            "last_contact_outcome": ["retained", "churned", "churned", "retained", "churned"],
            "account_status": ["active", "closed", "closed", "active", "closed"],
            "cancellation_reason": [None, "price", "price", None, "moved"],
        }
    )


@pytest.fixture
def products() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "product_id": ["P1", "P2", "P3"],
            "product_name": ["Tent", "Boots", "Lamp"],
            "category": ["Camping", "Footwear", "Accessories"],
            "unit_price": [120.0, 90.0, 25.0],
        }
    )


@pytest.fixture
def raw_orders() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "order_id": ["O1", "O2", "O2", "O3", "O4", "O5"],
            "customer_id": ["C1", "C1", "C1", "C2", "C3", "C4"],
            "product_id": ["P1", "P2", "P2", "P3", "P1", "P2"],
            "category": ["Camping", None, None, "Accessories", "Camping", "Footwear"],
            "order_ts": [
                "2024-06-01 10:00:00",
                "2024-06-15",
                "2024-06-15",
                "15/07/2024",
                "not-a-date",
                "2025-01-20 18:30:00",
            ],
            "quantity": [1, 2, 2, 0, 1, 1],
            "unit_price": [120.0, 90.0, 90.0, 25.0, 120.0, 90.0],
            "discount_pct": [0.0, 10.0, 10.0, 0.0, 0.0, 5.0],
            "gross_amount": [120.0, -162.0, -162.0, 0.0, 120.0, 85.5],
            "shipping_days": [3, 4, 4, 2, 999, 5],
            "returned": [0, 0, 0, 1, 0, 0],
            "delivery_status": ["delivered", "delivered", "delivered", "returned", "in_transit", "delivered"],
            "payment_method": ["card", "upi", "upi", "cod", "card", "card"],
            "device": ["mobile", "desktop", "desktop", "mobile", "mobile", "desktop"],
        }
    )


@pytest.fixture
def raw_tickets() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ticket_id": ["T1", "T2", "T2", "T3"],
            "customer_id": ["C1", "C2", "C2", "C3"],
            "created_at": ["2024-06-02", "10/06/2024", "10/06/2024", "2024-07-01 08:15:00"],
            "channel": ["email", "chat", "chat", "phone"],
            "issue_type": ["delivery", "refund", "refund", "product"],
            "priority": ["medium", "high", "high", "low"],
            "resolution_hours": [5.0, 999.0, 999.0, 12.0],
            "sentiment_score": [0.2, -1.6, -1.6, 0.5],
            "notes": ["Late delivery", "  angry about refund ", "  angry about refund ", ""],
        }
    )


@pytest.fixture
def customer_base() -> pd.DataFrame:
    """Six customers with enough history for RFM and window features."""
    return pd.DataFrame(
        {
            "customer_id": [f"C{i}" for i in range(1, 7)],
            "signup_date": pd.to_datetime(
                ["2023-01-15", "2023-03-01", "2023-05-20", "2023-08-10", "2024-01-01", "2024-02-01"]
            ),
            "city": ["Pune", "Mumbai", "Delhi", "Pune", "Mumbai", "Delhi"],
            "region": ["West", "West", "North", "West", "West", "North"],
            "age": [31, 42, 29, 55, 38, 44],
            "acquisition_channel": ["Organic Search", "Paid Search", "Social", "Email", "Referral", "Affiliate"],
            "loyalty_tier": ["Gold", "Silver", "Bronze", "Platinum", "Silver", "Bronze"],
            "marketing_opt_in": [1, 1, 0, 1, 0, 1],
            "email_domain": ["gmail.com", "nav.com", "yahoo.com", "gmail.com", "outlook.com", "nav.com"],
            "orders_total": [12, 8, 4, 15, 2, 3],
            "revenue_total": [24000.0, 9600.0, 2400.0, 45000.0, 900.0, 1500.0],
            "avg_order_value": [2000.0, 1200.0, 600.0, 3000.0, 450.0, 500.0],
            "first_order_ts": pd.to_datetime(
                ["2023-01-20", "2023-03-05", "2023-05-25", "2023-08-15", "2024-01-05", "2024-02-05"]
            ),
            "last_order_ts": pd.to_datetime(
                ["2025-03-20", "2025-01-10", "2024-11-01", "2025-03-28", "2024-09-01", "2024-12-15"]
            ),
            "returns_total": [1, 0, 1, 0, 0, 1],
            "avg_discount_pct": [5.0, 10.0, 0.0, 8.0, 12.0, 3.0],
            "avg_shipping_days": [3.0, 4.0, 5.0, 2.0, 6.0, 4.0],
            "categories_bought": [4, 3, 2, 5, 1, 2],
            "orders_30d": [2, 0, 0, 3, 0, 0],
            "orders_90d": [4, 1, 0, 6, 0, 0],
            "orders_prev_90d": [3, 2, 1, 4, 0, 1],
            "revenue_90d": [8000.0, 1200.0, 0.0, 18000.0, 0.0, 0.0],
            "revenue_prev_90d": [6000.0, 2400.0, 600.0, 12000.0, 0.0, 500.0],
            "tickets_total": [1, 2, 0, 0, 1, 1],
            "avg_sentiment": [0.2, -0.6, 0.0, 0.0, -0.3, 0.4],
            "avg_resolution_hours": [5.0, 20.0, 0.0, 0.0, 10.0, 3.0],
            "last_ticket_at": pd.to_datetime(
                ["2025-02-01", "2025-01-05", None, None, "2024-10-01", "2025-03-01"]
            ),
        }
    )


@pytest.fixture
def order_log() -> pd.DataFrame:
    """Orders spanning 2024-09-01 .. 2025-06-30 around the 2025-03-31 cutoff."""
    rows = []
    spec = {
        "C1": ["2024-10-01", "2024-12-01", "2025-02-01", "2025-03-15", "2025-04-20"],
        "C2": ["2024-09-10", "2025-01-10"],
        "C3": ["2024-11-01"],
        "C4": ["2024-10-05", "2024-12-05", "2025-01-20", "2025-03-01", "2025-05-01"],
        "C5": ["2024-09-01"],
        "C6": ["2024-12-20", "2025-02-14"],
    }
    for customer, dates in spec.items():
        for index, date in enumerate(dates):
            rows.append(
                {
                    "order_id": f"{customer}-{index}",
                    "customer_id": customer,
                    "product_id": "P1",
                    "category": "Camping",
                    "order_ts": pd.Timestamp(date),
                    "quantity": 1,
                    "unit_price": 100.0,
                    "discount_pct": 0.0,
                    "gross_amount": 100.0,
                    "shipping_days": 3,
                    "returned": 0,
                    "is_refund": 0,
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture
def feature_frame(customer_base, order_log) -> pd.DataFrame:
    """A small frame containing every model input plus the label."""
    from novacart.features.aggregate import window_features
    from novacart.features.build import ALL_FEATURES, compute_labels
    from novacart.features.datetime_features import add_calendar_features
    from novacart.features.rfm import add_rfm_features

    cutoff = pd.Timestamp("2025-03-31")
    windows = window_features(order_log, cutoff)
    overlapping = [column for column in windows.columns if column != "customer_id"]
    base = customer_base.drop(columns=[column for column in overlapping if column in customer_base.columns])

    frame = base.merge(windows, on="customer_id", how="left")
    frame = add_rfm_features(frame, cutoff)
    frame = add_calendar_features(frame, "signup_date", cutoff)
    frame["ticket_text"] = ["", "late delivery refund", "", "", "", "wrong size"]
    frame["ticket_word_count"] = frame["ticket_text"].str.split().str.len()
    frame["days_since_last_ticket"] = (cutoff - frame["last_ticket_at"]).dt.days.fillna(999)
    frame["tickets_per_year"] = frame["tickets_total"] / (frame["tenure_days"].clip(lower=1) / 365.25)
    frame["bought_last_30d"] = (frame["orders_30d"] > 0).astype(int)
    labels = compute_labels(order_log, cutoff)
    frame = frame.merge(labels, on="customer_id", how="left")
    frame["churned"] = frame["churned"].fillna(1).astype(int)
    missing = [column for column in ALL_FEATURES if column not in frame.columns]
    assert not missing, f"fixture missing features: {missing}"

    # Tile the six profiles so the TF-IDF vocabulary (min_df) and the encoders
    # have a realistic number of rows to learn from in a fast unit test.
    return pd.concat([frame] * 10, ignore_index=True)
