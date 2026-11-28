"""Synthetic data generator for the NovaCart capstone.

Design goals
------------
1. **Reproducible** - every value derives from ``project.seed`` in ``conf/config.yaml``.
2. **Realistic** - a latent engagement score drives purchase frequency, loyalty
   tier, support friction and churn, so the label is genuinely learnable
   (but not trivially so).
3. **Deliberately messy** - duplicates, missing values, inconsistent casing,
   sentinel values, mixed date formats and amount outliers are injected on
   purpose so that Unit 1 (cleaning & validation) has real work to do.
4. **No real data** - every row is fabricated.

Label design (this is the part most students get wrong)
------------------------------------------------------
Features are computed from events **up to** ``cutoff_date``. The label is
whether the customer places **no order in the following 90 days**. Computing
recency *after* the label window would leak the answer; we therefore generate
orders into the future window only for customers labelled ``churned = 0``.

Two post-outcome columns (``last_contact_outcome``, ``account_status``) are
injected as deliberate **leakage traps**; see ``notebooks/02``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config, load_config
from .logging_utils import banner, get_logger

LOGGER = get_logger(__name__)

# ---------------------------------------------------------------------------
# Reference data
# ---------------------------------------------------------------------------
CITIES: dict[str, tuple[str, float]] = {
    "Bengaluru": ("South", 0.14),
    "Mumbai": ("West", 0.13),
    "Delhi": ("North", 0.12),
    "Hyderabad": ("South", 0.10),
    "Pune": ("West", 0.09),
    "Chennai": ("South", 0.08),
    "Kolkata": ("East", 0.07),
    "Ahmedabad": ("West", 0.06),
    "Jaipur": ("North", 0.05),
    "Kochi": ("South", 0.04),
    "Lucknow": ("North", 0.04),
    "Indore": ("Central", 0.03),
    "Chandigarh": ("North", 0.03),
    "Guwahati": ("East", 0.02),
}

# channel -> (share, churn logit shift)
CHANNELS: dict[str, tuple[float, float]] = {
    "Organic Search": (0.26, -0.10),
    "Paid Search": (0.22, 0.10),
    "Social": (0.18, 0.25),
    "Email": (0.14, -0.15),
    "Referral": (0.12, -0.30),
    "Affiliate": (0.08, 0.15),
}

CATEGORIES: dict[str, tuple[float, list[str]]] = {
    "Tents": (0.16, ["Tent", "Dome Tent", "Expedition Tent"]),
    "Sleeping Bags": (0.14, ["Sleeping Bag", "Down Quilt", "Liner"]),
    "Backpacks": (0.18, ["Backpack", "Daypack", "Rucksack"]),
    "Footwear": (0.15, ["Trail Shoe", "Hiking Boot", "Sandals"]),
    "Apparel": (0.17, ["Jacket", "Fleece", "Trekking Trouser"]),
    "Cooking": (0.10, ["Stove", "Cook Set", "Water Filter"]),
    "Navigation": (0.10, ["GPS Device", "Compass", "Headlamp"]),
}

BRANDS = ["Alpine", "Summit", "Trailhead", "Ridge", "Canyon", "Glacier", "Granite", "Meadow"]
FIRST_NAMES = [
    "Aarav", "Ananya", "Rohan", "Priya", "Vikram", "Meera", "Arjun", "Ishita", "Kabir", "Sneha",
    "Aditya", "Nisha", "Rahul", "Tanvi", "Siddharth", "Kavya", "Manish", "Divya", "Nikhil", "Pooja",
    "Harsh", "Riya", "Yash", "Neha", "Dev", "Anjali", "Karan", "Simran", "Amit", "Lakshmi",
]
LAST_NAMES = [
    "Sharma", "Patel", "Iyer", "Reddy", "Nair", "Gupta", "Mehta", "Kulkarni", "Das", "Chopra",
    "Bose", "Rao", "Verma", "Joshi", "Menon", "Kapoor", "Bhat", "Sinha", "Pillai", "Desai",
]
EMAIL_DOMAINS = ["gmail.com", "outlook.com", "yahoo.in", "protonmail.com", "novacart.example"]

ISSUE_TYPES = [
    "Delivery Delay", "Damaged Item", "Refund Pending", "Wrong Item",
    "Product Quality", "Website Issue", "Billing",
]

NOTE_TEMPLATES: dict[str, list[str]] = {
    "negative": [
        "Order arrived {days} days late and the outer packaging was torn.",
        "Still waiting for my refund after {days} days. Extremely disappointed.",
        "Received the wrong {item} and support has not replied to my emails.",
        "The {item} broke on the second trip, quality is far below the price.",
        "Charged twice for the same order and nobody is fixing it.",
        "Website cancelled my payment but kept the order in limbo for {days} days.",
        "Delivery partner marked it delivered when nothing arrived at my address.",
    ],
    "neutral": [
        "Raised a query about the {item}; waiting for an update from the team.",
        "Requested an exchange for a different size, still in progress.",
        "Tracking link has not updated for {days} days, please check.",
        "Asked for an invoice copy for the {item}, awaiting response.",
        "The {item} is fine but delivery took longer than promised.",
    ],
    "positive": [
        "Support resolved my {item} issue quickly, thank you.",
        "Replacement {item} arrived on time and works perfectly.",
        "Refund processed within two days, great service.",
        "Very happy with the {item}, will order again.",
        "Agent was polite and fixed the billing mistake immediately.",
    ],
}

PAYMENT_METHODS = ["UPI", "Credit Card", "Debit Card", "Net Banking", "Cash on Delivery"]
DEVICES = ["Mobile", "Desktop", "Tablet"]
OS_BY_DEVICE = {"Mobile": ["Android", "iOS"], "Desktop": ["Windows", "macOS"], "Tablet": ["iPadOS", "Android"]}


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------
def build_products(rng: np.random.Generator) -> pd.DataFrame:
    """Create a 120-SKU catalogue with price, cost and supplier."""
    rows: list[dict] = []
    suppliers = ["Himalaya Works", "Ghats Gear", "Northwind Supply", "Deccan Outfitters", "BluePeak"]
    cat_names = list(CATEGORIES)
    cat_weights = np.array([CATEGORIES[c][0] for c in cat_names])
    cat_weights = cat_weights / cat_weights.sum()

    for index in range(1, 121):
        category = rng.choice(cat_names, p=cat_weights)
        noun = rng.choice(CATEGORIES[category][1])
        brand = rng.choice(BRANDS)
        price = float(np.round(np.exp(rng.normal(6.4, 0.55)), 2))  # ~ 300 - 3000
        margin = float(rng.uniform(0.28, 0.52))
        rows.append(
            {
                "product_id": f"P{index:04d}",
                "product_name": f"{brand} {noun} {rng.integers(100, 999)}",
                "category": category,
                "unit_price": price,
                "unit_cost": round(price * (1 - margin), 2),
                "supplier": rng.choice(suppliers),
                "weight_kg": round(float(rng.uniform(0.1, 6.5)), 2),
            }
        )
    return pd.DataFrame(rows)


def build_customers(
    rng: np.random.Generator, n: int, cutoff: pd.Timestamp
) -> tuple[pd.DataFrame, np.ndarray]:
    """Create customers plus their latent engagement score (never written to disk)."""
    cities = list(CITIES)
    city_p = np.array([CITIES[c][1] for c in cities])
    city_p = city_p / city_p.sum()
    chosen_cities = rng.choice(cities, size=n, p=city_p)

    channels = list(CHANNELS)
    channel_p = np.array([CHANNELS[c][0] for c in channels])
    channel_p = channel_p / channel_p.sum()
    chosen_channels = rng.choice(channels, size=n, p=channel_p)

    start = np.datetime64("2023-07-01", "D")
    max_signup = np.datetime64(cutoff.date(), "D") - np.timedelta64(200, "D")
    span = int((max_signup - start).astype(int))
    signup = start + rng.integers(0, span, n).astype("timedelta64[D]")

    # Latent engagement: Beta(2.2, 3.2), mean ~0.41.
    engagement = rng.beta(2.2, 3.2, n)

    first = rng.choice(FIRST_NAMES, n)
    last = rng.choice(LAST_NAMES, n)
    domains = rng.choice(EMAIL_DOMAINS, n, p=[0.55, 0.18, 0.14, 0.08, 0.05])
    email = [
        f"{f.lower()}.{l.lower()}{i % 97}@{d}"
        for i, (f, l, d) in enumerate(zip(first, last, domains))
    ]

    ages = np.clip(rng.normal(37, 11, n), 18, 74).round().astype(int)
    opt_in = np.where(rng.random(n) < 0.42 + 0.25 * engagement, "Y", "N")

    # Loyalty tier is derived from engagement (with a little noise).
    noisy = np.clip(engagement + rng.normal(0, 0.06, n), 0, 1)
    tier = np.select(
        [noisy < 0.34, noisy < 0.60, noisy < 0.84],
        ["Bronze", "Silver", "Gold"],
        default="Platinum",
    )

    frame = pd.DataFrame(
        {
            "customer_id": [f"C{i:06d}" for i in range(1, n + 1)],
            "first_name": first,
            "last_name": last,
            "email": email,
            "signup_date": pd.to_datetime(signup).strftime("%Y-%m-%d"),
            "city": chosen_cities,
            "region": [CITIES[c][0] for c in chosen_cities],
            "age": ages,
            "acquisition_channel": chosen_channels,
            "loyalty_tier": tier,
            "marketing_opt_in": opt_in,
        }
    )
    return frame, engagement


def simulate_churn(
    rng: np.random.Generator, customers: pd.DataFrame, engagement: np.ndarray
) -> np.ndarray:
    """Draw the latent churn label from engagement, channel and tier."""
    tier_shift = customers["loyalty_tier"].map(
        {"Bronze": 0.35, "Silver": 0.0, "Gold": -0.35, "Platinum": -0.70}
    ).to_numpy()
    channel_shift = customers["acquisition_channel"].map({c: v[1] for c, v in CHANNELS.items()}).to_numpy()

    logit = -2.90 - 5.2 * (engagement - 0.407) + tier_shift + channel_shift + rng.normal(0, 0.55, len(customers))
    probability = 1 / (1 + np.exp(-logit))
    return (rng.random(len(customers)) < probability).astype(int)


def simulate_orders(
    rng: np.random.Generator,
    customers: pd.DataFrame,
    products: pd.DataFrame,
    churn: np.ndarray,
    cutoff: pd.Timestamp,
    label_window_days: int,
    engagement: np.ndarray,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Generate order history plus the future-window orders that define the label.

    Returns the order frame and the boolean ``activated`` mask.
    """
    n = len(customers)
    signup = pd.to_datetime(customers["signup_date"])
    start_days = signup.values.astype("datetime64[D]").astype(int)
    cutoff_int = int(np.datetime64(cutoff.date(), "D").astype(int))

    tenure_years = (cutoff_int - start_days) / 365.25
    annual_rate = 0.8 + 11.0 * engagement
    expected = annual_rate * tenure_years
    n_orders = rng.poisson(expected)
    n_orders = np.clip(n_orders, 0, 60)

    # 8% of sign-ups never convert - kept in the data, excluded from modelling.
    never_bought = rng.random(n) < 0.08
    n_orders = np.where(never_bought, 0, n_orders)
    activated = n_orders >= 1

    # Churners stop before the cutoff; everyone else buys inside the label window.
    end_days = np.where(churn == 1, cutoff_int - 1, cutoff_int)

    counts = n_orders
    total = int(counts.sum())
    customer_index = np.repeat(np.arange(n), counts)
    start_rep = np.repeat(start_days, counts)
    end_rep = np.repeat(end_days, counts)

    # Guard against zero-length ranges for very new customers.
    span = np.maximum(end_rep - start_rep, 1)

    # Disengagement is visible before the cutoff: churners' orders cluster early in
    # their tenure, so their recency grows and their rolling counts fall. This is a
    # behavioural precursor, not a copy of the label - retained customers also have
    # dormant spells, and low-frequency churners can still look recent.
    skew = np.where(np.repeat(churn, counts) == 1, 2.2, 0.7)
    order_days = (start_rep + span * (rng.random(total) ** skew)).astype(int)

    # Future-window order for every activated non-churner.
    future_mask = activated & (churn == 0)
    n_future = int(future_mask.sum())
    future_days = cutoff_int + 1 + rng.integers(0, label_window_days, n_future)
    customer_index = np.concatenate([customer_index, np.flatnonzero(future_mask)])
    order_days = np.concatenate([order_days, future_days])

    order_ts = pd.to_datetime(order_days, unit="D", origin="unix")

    product_ids = products["product_id"].to_numpy()
    product_price = products.set_index("product_id")["unit_price"]
    product_category = products.set_index("product_id")["category"]

    # Popularity weighting: a few SKUs sell much more than the rest.
    popularity = rng.pareto(1.6, len(product_ids)) + 0.2
    popularity = popularity / popularity.sum()
    chosen_products = rng.choice(product_ids, size=len(order_ts), p=popularity)

    quantity = rng.choice([1, 2, 3, 4], size=len(order_ts), p=[0.66, 0.22, 0.09, 0.03])
    discount = rng.choice([0, 5, 10, 15, 20, 25, 30], size=len(order_ts), p=[0.52, 0.14, 0.12, 0.10, 0.06, 0.04, 0.02])
    unit_price = product_price.reindex(chosen_products).to_numpy()
    gross = np.round(quantity * unit_price * (1 - discount / 100), 2)

    shipping_days = np.clip(rng.poisson(3.5, len(order_ts)) + 1, 1, 20)
    delivery_status = rng.choice(
        ["Delivered", "Returned", "Cancelled", "In Transit"], size=len(order_ts), p=[0.928, 0.042, 0.020, 0.010]
    )
    returned = np.where(delivery_status == "Returned", 1, (rng.random(len(order_ts)) < 0.02).astype(int))

    frame = pd.DataFrame(
        {
            "order_ts": order_ts,
            "customer_id": customers["customer_id"].to_numpy()[customer_index],
            "product_id": chosen_products,
            "category": product_category.reindex(chosen_products).to_numpy(),
            "quantity": quantity,
            "unit_price": np.round(unit_price, 2),
            "discount_pct": discount,
            "gross_amount": gross,
            "shipping_days": shipping_days,
            "delivery_status": delivery_status,
            "returned": returned,
            "payment_method": rng.choice(PAYMENT_METHODS, len(order_ts), p=[0.44, 0.26, 0.16, 0.08, 0.06]),
            "device": rng.choice(DEVICES, len(order_ts), p=[0.68, 0.24, 0.08]),
        }
    )
    frame = frame.sort_values("order_ts").reset_index(drop=True)
    years = frame["order_ts"].dt.year.astype(str)
    sequence = frame.groupby(years).cumcount() + 1
    frame.insert(0, "order_id", "NC-" + years + "-" + sequence.map(lambda x: f"{x:06d}"))
    return frame, activated


def build_tickets(
    rng: np.random.Generator,
    customers: pd.DataFrame,
    cutoff: pd.Timestamp,
    engagement: np.ndarray,
) -> pd.DataFrame:
    """Support tickets generated from a latent service-friction score.

    Friction is a noisy function of engagement, **not** of the churn label. Using
    the label here would make sentiment a perfect proxy for the target and hand
    the model a leak that no amount of preprocessing could detect - the same
    mistake as a post-outcome CRM field.
    """
    signup = pd.to_datetime(customers["signup_date"]).values.astype("datetime64[D]").astype(int)
    cutoff_int = int(np.datetime64(cutoff.date(), "D").astype(int))

    # Latent friction: low-engagement customers hit more problems and rate them worse.
    friction = np.clip(0.62 - 1.05 * engagement + rng.normal(0, 0.28, len(customers)), 0, 1)

    propensity = 0.10 + 0.55 * friction
    counts = rng.poisson(propensity * 2.4)
    counts = np.clip(counts, 0, 8)
    total = int(counts.sum())
    if total == 0:
        return pd.DataFrame(columns=["ticket_id", "customer_id", "created_at", "channel", "issue_type", "priority", "resolution_hours", "sentiment_score", "notes"])

    idx = np.repeat(np.arange(len(customers)), counts)
    start_rep = np.repeat(signup, counts)
    span = np.maximum(cutoff_int - 5 - start_rep, 1)
    created = pd.to_datetime((start_rep + rng.random(total) * span).astype(int), unit="D", origin="unix")

    friction_rep = friction[idx]
    issue = rng.choice(ISSUE_TYPES, size=total, p=[0.24, 0.13, 0.16, 0.10, 0.14, 0.13, 0.10])
    priority = rng.choice(["Low", "Medium", "High"], size=total, p=[0.34, 0.46, 0.20])

    base_hours = rng.lognormal(2.6, 0.7, total)
    resolution = np.round(base_hours * (1 + 1.3 * friction_rep), 1)

    sentiment = np.clip(rng.normal(0.42 - 1.35 * friction_rep, 0.38, total), -1, 1)

    notes: list[str] = []
    for i in range(total):
        bucket = "negative" if sentiment[i] < -0.05 else ("neutral" if sentiment[i] < 0.45 else "positive")
        template = NOTE_TEMPLATES[bucket][rng.integers(len(NOTE_TEMPLATES[bucket]))]
        notes.append(
            template.format(
                days=int(rng.integers(2, 21)),
                item=str(issue[i]).lower(),
            )
        )

    frame = pd.DataFrame(
        {
            "ticket_id": [f"T{i:07d}" for i in range(1, total + 1)],
            "customer_id": customers["customer_id"].to_numpy()[idx],
            "created_at": created,
            "channel": rng.choice(["Email", "Chat", "Phone", "Social"], total, p=[0.42, 0.33, 0.17, 0.08]),
            "issue_type": issue,
            "priority": priority,
            "resolution_hours": resolution,
            "sentiment_score": np.round(sentiment, 3),
            "notes": notes,
        }
    )
    return frame


def build_sessions(
    rng: np.random.Generator,
    customers: pd.DataFrame,
    activated: np.ndarray,
    cutoff: pd.Timestamp,
    engagement: np.ndarray,
) -> list[dict]:
    """Nested JSON browsing sessions - the payload served by the mock REST API."""
    signup = pd.to_datetime(customers["signup_date"]).values.astype("datetime64[D]").astype(int)
    cutoff_int = int(np.datetime64(cutoff.date(), "D").astype(int))

    counts = rng.poisson(0.4 + 2.6 * engagement)
    counts = np.where(activated, counts, 0)
    counts = np.clip(counts, 0, 12)

    sessions: list[dict] = []
    session_no = 1
    for i in np.flatnonzero(counts):
        for _ in range(int(counts[i])):
            day = int(rng.integers(int(signup[i]), cutoff_int))
            start = pd.to_datetime(day, unit="D") + pd.Timedelta(
                seconds=int(rng.integers(6 * 3600, 23 * 3600))
            )
            device = str(rng.choice(DEVICES, p=[0.68, 0.24, 0.08]))
            pages = int(rng.integers(2, 14))
            duration = int(rng.integers(45, 1800))
            events = [
                {
                    "type": str(rng.choice(["page_view", "add_to_cart", "checkout_start", "purchase"], p=[0.72, 0.15, 0.08, 0.05])),
                    "ts": (start + pd.Timedelta(seconds=int(rng.integers(0, duration)))).isoformat(),
                }
                for _ in range(pages)
            ]
            sessions.append(
                {
                    "session_id": f"S{session_no:07d}",
                    "customer": {
                        "customer_id": str(customers["customer_id"].iloc[i]),
                        "segment": str(customers["loyalty_tier"].iloc[i]),
                    },
                    "device": {"type": device, "os": str(rng.choice(OS_BY_DEVICE[device]))},
                    "started_at": start.isoformat(),
                    "pages_viewed": pages,
                    "duration_seconds": duration,
                    "events": events,
                }
            )
            session_no += 1
    return sessions


# ---------------------------------------------------------------------------
# Deliberate defects (Unit 1 material)
# ---------------------------------------------------------------------------
def inject_customer_defects(frame: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    out = frame.copy()
    n = len(out)

    # Mixed date formats, exactly as exported by three different legacy systems.
    signup = pd.to_datetime(out["signup_date"])
    style = rng.choice(["iso", "dmy", "mon"], size=n, p=[0.88, 0.06, 0.06])
    formatted = []
    for ts, fmt in zip(signup, style):
        if fmt == "dmy":
            formatted.append(f"{ts.day:02d}/{ts.month:02d}/{ts.year}")
        elif fmt == "mon":
            formatted.append(f"{ts.day:02d} {ts.strftime('%b')} {ts.year}")
        else:
            formatted.append(ts.strftime("%Y-%m-%d"))
    out["signup_date"] = formatted

    # Malformed / upper-cased / missing e-mail addresses.
    email = out["email"].astype("object").copy()
    malformed = rng.choice(n, size=int(0.03 * n), replace=False)
    email.iloc[malformed] = email.iloc[malformed].str.replace("@", "", regex=False)
    upper = rng.choice(n, size=int(0.04 * n), replace=False)
    email.iloc[upper] = email.iloc[upper].str.upper()
    missing = rng.choice(n, size=int(0.02 * n), replace=False)
    email.iloc[missing] = np.nan
    out["email"] = email

    # Sentinel and impossible ages.
    age = out["age"].astype("float64")
    age.iloc[rng.choice(n, size=int(0.004 * n), replace=False)] = 999
    age.iloc[rng.choice(n, size=int(0.003 * n), replace=False)] = -1
    age.iloc[rng.choice(n, size=int(0.03 * n), replace=False)] = np.nan
    out["age"] = age

    # Inconsistent channel casing / stray whitespace.
    channel = out["acquisition_channel"].astype("object").copy()
    dirty = rng.choice(n, size=int(0.08 * n), replace=False)
    for i in dirty:
        value = str(channel.iloc[i])
        variant = rng.choice(["upper", "lower", "space", "underscore"])
        if variant == "upper":
            channel.iloc[i] = value.upper()
        elif variant == "lower":
            channel.iloc[i] = value.lower()
        elif variant == "space":
            channel.iloc[i] = f"  {value} "
        else:
            channel.iloc[i] = value.replace(" ", "_")
    out["acquisition_channel"] = channel

    out.loc[rng.choice(n, size=int(0.04 * n), replace=False), "loyalty_tier"] = np.nan

    # Boolean-ish mess.
    opt_in = out["marketing_opt_in"].astype("object")
    mapping = {"Y": ["Y", "yes", "TRUE", "1"], "N": ["N", "no", "FALSE", "0"]}
    out["marketing_opt_in"] = [
        str(rng.choice(mapping[v])) if rng.random() > 0.03 else np.nan for v in opt_in
    ]

    # Duplicate customer records (1.5%).
    duplicates = out.sample(frac=0.015, random_state=int(rng.integers(1_000_000)))
    return pd.concat([out, duplicates], ignore_index=True)


def inject_order_defects(frame: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    out = frame.copy()
    n = len(out)

    out.loc[rng.choice(n, size=int(0.02 * n), replace=False), "category"] = np.nan
    out.loc[rng.choice(n, size=int(0.002 * n), replace=False), "quantity"] = 0
    out.loc[rng.choice(n, size=int(0.002 * n), replace=False), "shipping_days"] = 999

    # Returns recorded as negative amounts, a few placeholder prices, a few zeros.
    negative = rng.choice(n, size=int(0.010 * n), replace=False)
    out.loc[negative, "gross_amount"] = -out.loc[negative, "gross_amount"].abs()
    out.loc[rng.choice(n, size=int(0.002 * n), replace=False), "gross_amount"] = 99999.0
    out.loc[rng.choice(n, size=int(0.003 * n), replace=False), "gross_amount"] = 0.0

    timestamps = out["order_ts"].astype("object")
    timestamps.iloc[rng.choice(n, size=int(0.005 * n), replace=False)] = np.nan
    out["order_ts"] = timestamps

    duplicates = out.sample(frac=0.010, random_state=int(rng.integers(1_000_000)))
    return pd.concat([out, duplicates], ignore_index=True)


def inject_ticket_defects(frame: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    out = frame.copy()
    n = len(out)
    if n == 0:
        return out
    out.loc[rng.choice(n, size=int(0.06 * n), replace=False), "notes"] = np.nan
    out.loc[rng.choice(n, size=int(0.005 * n), replace=False), "resolution_hours"] = 9999.0
    out.loc[rng.choice(n, size=int(0.005 * n), replace=False), "sentiment_score"] = 5.0
    return out


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def generate_all(cfg: Config | None = None) -> dict[str, pd.DataFrame]:
    """Generate every raw source and write it to ``data/raw``."""
    cfg = cfg or load_config()
    rng = np.random.default_rng(cfg.seed)
    cutoff = pd.Timestamp(cfg.cutoff_date)
    label_window = int(cfg.get("project.label_window_days", 90))
    raw_dir = cfg.path("raw", create=True)

    banner(LOGGER, "Generating synthetic NovaCart data (seed=%s)" % cfg.seed)

    products = build_products(rng)
    customers, engagement = build_customers(rng, n=12_000, cutoff=cutoff)
    churn = simulate_churn(rng, customers, engagement)
    orders, activated = simulate_orders(
        rng, customers, products, churn, cutoff, label_window, engagement
    )

    # Only customers who actually ordered can churn in the cohort sense.
    churn = np.where(activated, churn, 0)
    customers = customers.copy()
    customers["churned"] = churn  # private; removed before writing
    tickets = build_tickets(rng, customers, cutoff, engagement)
    sessions = build_sessions(rng, customers, activated, cutoff, engagement)

    # Post-outcome leakage traps (deliberately realistic CRM fields).
    n = len(customers)
    leak = []
    status = []
    reason = []
    for value in churn:
        if value == 1:
            leak.append(rng.choice(["requested account closure", "no response", "resolved"], p=[0.62, 0.15, 0.23]))
            status.append(rng.choice(["closed", "dormant", "active"], p=[0.70, 0.25, 0.05]))
            reason.append(rng.choice(["price", "product quality", "delivery", "switched to competitor"], p=[0.28, 0.26, 0.22, 0.24]))
        else:
            leak.append(rng.choice(["resolved", "callback scheduled", "no contact"], p=[0.55, 0.20, 0.25]))
            status.append(rng.choice(["closed", "dormant", "active"], p=[0.03, 0.12, 0.85]))
            reason.append("")
    customers["last_contact_outcome"] = leak
    customers["account_status"] = status
    customers["cancellation_reason"] = reason
    customers["churned"] = churn

    customers_dirty = inject_customer_defects(customers.drop(columns=["churned"]), rng)
    orders_dirty = inject_order_defects(orders, rng)
    tickets_dirty = inject_ticket_defects(tickets, rng)

    # Persist. ``signup_date`` stays a string on purpose (mixed formats).
    customers_dirty.to_csv(raw_dir / "customers.csv", index=False)
    orders_dirty.to_csv(raw_dir / "orders.csv", index=False)
    products.to_csv(raw_dir / "products.csv", index=False)
    tickets_dirty.to_csv(raw_dir / "support_tickets.csv", index=False)

    with (raw_dir / "web_sessions.json").open("w", encoding="utf-8") as handle:
        json.dump(sessions, handle, separators=(",", ":"))

    # A compact ground-truth file is kept out of the modelling inputs and is
    # used only by tests and the evaluation notebook.
    truth = customers.loc[activated, ["customer_id", "churned"]].copy()
    truth.to_csv(raw_dir / "_ground_truth.csv", index=False)

    LOGGER.info("customers.csv       %6d rows x %d cols", *customers_dirty.shape)
    LOGGER.info("orders.csv          %6d rows x %d cols", *orders_dirty.shape)
    LOGGER.info("products.csv        %6d rows x %d cols", *products.shape)
    LOGGER.info("support_tickets.csv %6d rows x %d cols", *tickets_dirty.shape)
    LOGGER.info("web_sessions.json   %6d sessions", len(sessions))
    LOGGER.info(
        "Activated cohort: %d customers | churn rate %.2f%%",
        int(activated.sum()),
        100 * float(churn[activated].mean()),
    )

    return {
        "customers": customers_dirty,
        "orders": orders_dirty,
        "products": products,
        "tickets": tickets_dirty,
        "sessions": pd.DataFrame(sessions),
    }


def main() -> None:
    generate_all()


if __name__ == "__main__":
    main()
