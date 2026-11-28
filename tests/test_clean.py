"""Unit tests for the cleaning layer (Unit 1, Sessions 6 and 9)."""

from __future__ import annotations

import pandas as pd

from novacart.clean import (
    CleaningLog,
    canonicalise,
    clean_customers,
    clean_email,
    clean_orders,
    clean_tickets,
    coerce_bool,
    parse_mixed_dates,
    standardise_text,
)


def test_parse_mixed_dates_handles_every_export_format():
    series = pd.Series(
        [
            "2024-01-05",
            "05/02/2024",
            "07 Mar 2024",
            "2024-04-01 09:30:00",
            "2024-01-05T10:00:00",
            "not-a-date",
        ]
    )
    parsed = parse_mixed_dates(series)
    assert parsed.iloc[0] == pd.Timestamp("2024-01-05")
    assert parsed.iloc[1] == pd.Timestamp("2024-02-05")
    assert parsed.iloc[2] == pd.Timestamp("2024-03-07")
    assert parsed.iloc[3] == pd.Timestamp("2024-04-01 09:30:00")
    assert parsed.iloc[4] == pd.Timestamp("2024-01-05 10:00:00")
    assert pd.isna(parsed.iloc[5])


def test_clean_email_rejects_malformed_addresses():
    series = pd.Series(["ADA@Example.com", " not-an-email ", "x@y.io"])
    cleaned = clean_email(series)
    assert cleaned.iloc[0] == "ada@example.com"
    assert pd.isna(cleaned.iloc[1])
    assert cleaned.iloc[2] == "x@y.io"


def test_text_and_boolean_helpers():
    assert standardise_text(pd.Series(["  a   b "])).iloc[0] == "A B"
    flags = coerce_bool(pd.Series(["yes", "N", "1", "maybe"]))
    assert flags.iloc[0] == True  # noqa: E712
    assert flags.iloc[1] == False  # noqa: E712
    assert flags.iloc[2] == True  # noqa: E712
    assert pd.isna(flags.iloc[3])
    assert canonicalise(pd.Series(["paid_search"]), {"paid search": "Paid Search"}).iloc[0] == "Paid Search"


def test_clean_customers_deduplicates_and_repairs(raw_customers):
    log = CleaningLog()
    cleaned = clean_customers(raw_customers, log)

    assert len(cleaned) == 4
    assert cleaned["customer_id"].is_unique
    # The duplicate C2 row is dropped and the surviving signup date is parsed.
    c2 = cleaned.loc[cleaned["customer_id"] == "C2"].iloc[0]
    assert c2["signup_date"] == pd.Timestamp("2024-02-05")
    # Malformed e-mail becomes NA but the domain column survives.
    assert pd.isna(cleaned.loc[cleaned["customer_id"] == "C3", "email"].iloc[0])
    assert cleaned["email_domain"].notna().sum() == 3
    # Sentinel ages (999, -3) are removed and imputed.
    assert cleaned["age"].between(13, 100).all()
    # Vocabulary is canonicalised.
    assert set(cleaned["acquisition_channel"]) <= {
        "Organic Search",
        "Paid Search",
        "Social",
        "Email",
        "Referral",
        "Affiliate",
        "Unknown",
    }
    assert cleaned["marketing_opt_in"].dtype == bool
    # The log captured the work.
    assert log.total("customers") >= 2
    assert not log.to_frame().empty


def test_clean_orders_repairs_amounts_and_drops_bad_timestamps(raw_orders, products):
    log = CleaningLog()
    cleaned = clean_orders(raw_orders, products, log)

    assert len(cleaned) == 4  # one duplicate + one unparseable timestamp
    assert cleaned["order_id"].is_unique
    assert cleaned["order_ts"].notna().all()
    # Refund rows are flagged and stored as a positive magnitude.
    refund = cleaned.loc[cleaned["order_id"] == "O2"].iloc[0]
    assert refund["is_refund"] == 1
    assert refund["gross_amount"] == 162.0
    # A zero quantity is clipped and the zero amount recomputed from price.
    repaired = cleaned.loc[cleaned["order_id"] == "O3"].iloc[0]
    assert repaired["quantity"] == 1
    assert repaired["gross_amount"] == 25.0
    # The 999 shipping sentinel is replaced with a plausible median.
    assert cleaned["shipping_days"].max() < 60
    assert cleaned["category"].notna().all()


def test_clean_tickets_normalises_text_and_sentinels(raw_tickets):
    log = CleaningLog()
    cleaned = clean_tickets(raw_tickets, log)

    assert len(cleaned) == 3
    assert cleaned["ticket_id"].is_unique
    assert cleaned["resolution_hours"].max() < 500
    assert cleaned["sentiment_score"].between(-1, 1).all()
    assert (cleaned["notes"] != "").sum() == 2
    assert cleaned["priority"].str.istitle().all()
