"""Data cleaning and transformation (Unit 1, Sessions 6 and 9).

Every function is pure (returns a new frame) and records what it changed in a
:class:`CleaningLog`, so the cleaning notebook can print an auditable summary
instead of "I ran some code and it looked fine".
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .logging_utils import get_logger

LOGGER = get_logger(__name__)

EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[A-Za-z]{2,}$")

# Formats observed across the three legacy exports (and pandas' own CSV writer).
DATE_FORMATS = (
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%d",
    "%Y-%m-%dT%H:%M:%S",
    "%d/%m/%Y",
    "%d %b %Y",
    "%Y/%m/%d",
    "%d-%m-%Y",
)

CANONICAL_CHANNELS = {
    "organic search": "Organic Search",
    "paid search": "Paid Search",
    "social": "Social",
    "email": "Email",
    "referral": "Referral",
    "affiliate": "Affiliate",
}

CANONICAL_TIERS = {
    "bronze": "Bronze",
    "silver": "Silver",
    "gold": "Gold",
    "platinum": "Platinum",
}

TRUE_VALUES = {"y", "yes", "true", "1", "t"}
FALSE_VALUES = {"n", "no", "false", "0", "f"}


@dataclass
class CleaningLog:
    """Accumulates the effect of each cleaning step."""

    entries: list[dict] = field(default_factory=list)

    def record(self, step: str, table: str, rows_affected: int, detail: str = "") -> None:
        self.entries.append(
            {
                "table": table,
                "step": step,
                "rows_affected": int(rows_affected),
                "detail": detail,
            }
        )
        LOGGER.info("[%s] %-32s %6d rows  %s", table, step, rows_affected, detail)

    def to_frame(self) -> pd.DataFrame:
        if not self.entries:
            return pd.DataFrame(columns=["table", "step", "rows_affected", "detail"])
        return pd.DataFrame(self.entries)

    def total(self, table: str) -> int:
        return int(sum(e["rows_affected"] for e in self.entries if e["table"] == table))


# ---------------------------------------------------------------------------
# Primitive cleaners
# ---------------------------------------------------------------------------
def parse_mixed_dates(series: pd.Series) -> pd.Series:
    """Parse dates exported in several formats (ISO, dd/mm/yyyy, dd Mon yyyy)."""
    text = series.astype("string").str.strip()
    parsed = pd.Series(pd.NaT, index=text.index, dtype="datetime64[ns]")
    for fmt in DATE_FORMATS:
        missing = parsed.isna()
        if not missing.any():
            break
        parsed = parsed.fillna(pd.to_datetime(text[missing], format=fmt, errors="coerce"))
    return parsed


def standardise_text(series: pd.Series) -> pd.Series:
    """Trim, collapse whitespace and title-case free text."""
    cleaned = (
        series.astype("string")
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
        .str.title()
    )
    return cleaned.replace({"": pd.NA, "Nan": pd.NA})


def canonicalise(series: pd.Series, lookup: dict[str, str], default: str | None = None) -> pd.Series:
    """Map noisy variants (case, spaces, underscores) onto canonical labels."""
    key = (
        series.astype("string")
        .str.replace(r"[\s_]+", " ", regex=True)
        .str.strip()
        .str.lower()
    )
    mapped = key.map(lookup)
    if default is not None:
        mapped = mapped.fillna(default)
    return mapped.astype("string")


def clean_email(series: pd.Series) -> pd.Series:
    """Lower-case, trim and blank out syntactically invalid addresses."""
    email = series.astype("string").str.strip().str.lower()
    valid = email.str.match(EMAIL_PATTERN, na=False)
    return email.where(valid, pd.NA)


def coerce_bool(series: pd.Series) -> pd.Series:
    """Normalise Y/N, yes/no, TRUE/FALSE, 1/0 into a nullable boolean."""
    key = series.astype("string").str.strip().str.lower()
    result = pd.Series(pd.NA, index=series.index, dtype="boolean")
    result[key.isin(TRUE_VALUES)] = True
    result[key.isin(FALSE_VALUES)] = False
    return result


# ---------------------------------------------------------------------------
# Table cleaners
# ---------------------------------------------------------------------------
def clean_customers(raw: pd.DataFrame, log: CleaningLog) -> pd.DataFrame:
    """Clean the customer master table."""
    frame = raw.copy()
    start_rows = len(frame)

    # 1. Exact duplicates.
    before = len(frame)
    frame = frame.drop_duplicates().reset_index(drop=True)
    log.record("drop exact duplicates", "customers", before - len(frame))

    # 2. Duplicate business keys: keep the most complete record.
    before = len(frame)
    frame["_completeness"] = frame.notna().sum(axis=1)
    frame = (
        frame.sort_values("_completeness", ascending=False)
        .drop_duplicates(subset="customer_id", keep="first")
        .drop(columns="_completeness")
        .reset_index(drop=True)
    )
    log.record("deduplicate on customer_id", "customers", before - len(frame), "kept most complete row")

    # 3. Dates.
    frame["signup_date"] = parse_mixed_dates(frame["signup_date"])
    bad_dates = int(frame["signup_date"].isna().sum())
    frame = frame.dropna(subset=["signup_date"]).reset_index(drop=True)
    log.record("parse signup_date", "customers", bad_dates, "ISO / dd-mm-yyyy / dd Mon yyyy")

    # 4. Names and e-mail.
    frame["first_name"] = standardise_text(frame["first_name"])
    frame["last_name"] = standardise_text(frame["last_name"])
    raw_email = frame["email"].astype("string")
    frame["email"] = clean_email(frame["email"])
    invalid_email = int(raw_email.notna().sum() - frame["email"].notna().sum())
    log.record("normalise email", "customers", invalid_email, "lower-cased; malformed -> NA")
    frame["email_domain"] = frame["email"].str.split("@").str[-1]

    # 5. Sentinels and impossible values in age.
    age = pd.to_numeric(frame["age"], errors="coerce")
    invalid_age = ((age < 13) | (age > 100)).sum()
    frame["age"] = age.where((age >= 13) & (age <= 100))
    log.record("sentinel age -> NA", "customers", int(invalid_age), "999 / negative / >100")

    # 6. Categorical canonicalisation.
    frame["acquisition_channel"] = canonicalise(
        frame["acquisition_channel"], CANONICAL_CHANNELS, default="Unknown"
    )
    frame["loyalty_tier"] = canonicalise(frame["loyalty_tier"], CANONICAL_TIERS, default="Unknown")
    frame["marketing_opt_in"] = coerce_bool(frame["marketing_opt_in"]).fillna(False).astype(bool)
    frame["city"] = standardise_text(frame["city"])
    frame["region"] = standardise_text(frame["region"])

    # 7. Impute the small amount of missing age with the city median, then global.
    missing_age = int(frame["age"].isna().sum())
    city_median = frame.groupby("city")["age"].transform("median")
    frame["age"] = frame["age"].fillna(city_median).fillna(frame["age"].median()).round(0)
    log.record("impute age", "customers", missing_age, "city median, then global median")

    # 8. Explicitly flagged text columns (kept for the leakage audit).
    for column in ("last_contact_outcome", "account_status", "cancellation_reason"):
        if column in frame:
            frame[column] = frame[column].astype("string").str.strip().replace({"": pd.NA})

    frame["is_duplicate_id"] = frame["customer_id"].duplicated(keep=False)
    log.record("clean customers", "customers", start_rows - len(frame), "rows removed in total")
    return frame


def clean_orders(raw: pd.DataFrame, products: pd.DataFrame, log: CleaningLog) -> pd.DataFrame:
    """Clean the transaction table and reconcile amounts."""
    frame = raw.copy()

    before = len(frame)
    frame = frame.drop_duplicates().reset_index(drop=True)
    log.record("drop exact duplicates", "orders", before - len(frame))

    before = len(frame)
    frame = frame.drop_duplicates(subset="order_id", keep="first").reset_index(drop=True)
    log.record("deduplicate on order_id", "orders", before - len(frame))

    # Timestamps: unparseable rows cannot be used for time-based features.
    frame["order_ts"] = parse_mixed_dates(frame["order_ts"])
    bad_ts = int(frame["order_ts"].isna().sum())
    frame = frame.dropna(subset=["order_ts"]).reset_index(drop=True)
    log.record("drop unparseable timestamps", "orders", bad_ts)

    # Category is recoverable from the product catalogue.
    catalogue = products.set_index("product_id")["category"]
    missing_category = int(frame["category"].isna().sum())
    frame["category"] = frame["category"].fillna(frame["product_id"].map(catalogue)).fillna("Unknown")
    log.record("repair category", "orders", missing_category, "looked up from products")

    # Quantity: zero is impossible for a sale.
    bad_qty = int((pd.to_numeric(frame["quantity"], errors="coerce") <= 0).sum())
    frame["quantity"] = pd.to_numeric(frame["quantity"], errors="coerce").fillna(1).clip(lower=1)
    log.record("clip quantity", "orders", bad_qty, "<=0 -> 1")

    # Amounts: sign errors, sentinels and zeros are rebuilt from price x qty x discount.
    amount = pd.to_numeric(frame["gross_amount"], errors="coerce")
    frame["is_refund"] = (amount < 0).astype(int)
    refunds = int(frame["is_refund"].sum())
    amount = amount.abs()

    recomputed = (
        frame["quantity"] * pd.to_numeric(frame["unit_price"], errors="coerce")
        * (1 - pd.to_numeric(frame["discount_pct"], errors="coerce").fillna(0) / 100)
    ).round(2)
    invalid_amount = amount.isna() | (amount <= 0) | (amount > 50_000)
    amount = amount.where(~invalid_amount, recomputed)
    frame["gross_amount"] = amount.round(2)
    log.record(
        "repair gross_amount",
        "orders",
        int(invalid_amount.sum()),
        f"recomputed {int(invalid_amount.sum())} rows; {refunds} refunds flagged",
    )

    # Shipping days: 999 is a placeholder, not a real duration.
    shipping = pd.to_numeric(frame["shipping_days"], errors="coerce")
    sentinel = (shipping >= 60).sum()
    shipping = shipping.where(shipping < 60)
    frame["shipping_days"] = shipping.fillna(shipping.median())
    log.record("sentinel shipping_days -> median", "orders", int(sentinel))

    # Canonical text fields.
    for column in ("delivery_status", "payment_method", "device"):
        frame[column] = standardise_text(frame[column])
    frame["returned"] = pd.to_numeric(frame["returned"], errors="coerce").fillna(0).astype(int)
    frame["discount_pct"] = pd.to_numeric(frame["discount_pct"], errors="coerce").fillna(0).clip(0, 90)

    return frame


def clean_tickets(raw: pd.DataFrame, log: CleaningLog) -> pd.DataFrame:
    """Clean support tickets, including the free-text column."""
    frame = raw.copy()

    before = len(frame)
    frame = frame.drop_duplicates(subset="ticket_id", keep="first").reset_index(drop=True)
    log.record("deduplicate on ticket_id", "support_tickets", before - len(frame))

    frame["created_at"] = parse_mixed_dates(frame["created_at"])
    bad = int(frame["created_at"].isna().sum())
    frame = frame.dropna(subset=["created_at"]).reset_index(drop=True)
    log.record("drop unparseable created_at", "support_tickets", bad)

    hours = pd.to_numeric(frame["resolution_hours"], errors="coerce")
    sentinel = (hours >= 500).sum()
    hours = hours.where(hours < 500)
    frame["resolution_hours"] = hours.fillna(hours.median())
    log.record("sentinel resolution_hours -> median", "support_tickets", int(sentinel))

    sentiment = pd.to_numeric(frame["sentiment_score"], errors="coerce")
    out_of_range = ((sentiment < -1) | (sentiment > 1)).sum()
    frame["sentiment_score"] = sentiment.clip(-1, 1)
    log.record("clip sentiment_score", "support_tickets", int(out_of_range), "to [-1, 1]")

    notes = frame["notes"].astype("string").str.replace(r"\s+", " ", regex=True).str.strip()
    frame["has_notes"] = notes.notna() & (notes != "")
    missing_notes = int((~frame["has_notes"]).sum())
    frame["notes"] = notes.fillna("")
    log.record("normalise ticket notes", "support_tickets", missing_notes, "missing -> empty string")

    for column in ("channel", "issue_type", "priority"):
        frame[column] = standardise_text(frame[column])

    return frame


def build_ticket_text(tickets: pd.DataFrame) -> pd.DataFrame:
    """Concatenate a customer's ticket notes into one document for TF-IDF."""
    grouped = (
        tickets.sort_values("created_at")
        .groupby("customer_id")
        .agg(
            ticket_text=("notes", lambda values: " . ".join(v for v in values if v)),
            tickets_total=("ticket_id", "count"),
            avg_sentiment=("sentiment_score", "mean"),
            avg_resolution_hours=("resolution_hours", "mean"),
            max_resolution_hours=("resolution_hours", "max"),
            last_ticket_at=("created_at", "max"),
            high_priority_tickets=("priority", lambda values: int((values == "High").sum())),
        )
        .reset_index()
    )
    return grouped
