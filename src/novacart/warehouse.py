"""SQLite warehouse and the SQL layer that builds ``customer_base``.

Unit 1, Session 4 is about pandas *and* SQL. Rather than choosing, this project
loads raw files with pandas, writes clean tables into SQLite, and uses SQL to
build the customer-level aggregate table. Everything downstream (feature
engineering) reads that table back into pandas.
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import text

from .acquire import get_engine, read_sql
from .config import Config, load_config
from .logging_utils import get_logger

LOGGER = get_logger(__name__)

DATETIME_COLUMNS = {
    "customers": ["signup_date"],
    "orders": ["order_ts"],
    "support_tickets": ["created_at"],
    "products": [],
}

CUSTOMER_BASE_SQL = """
DROP TABLE IF EXISTS customer_base;
CREATE TABLE customer_base AS
SELECT
    c.customer_id,
    c.signup_date,
    c.city,
    c.region,
    c.age,
    c.acquisition_channel,
    c.loyalty_tier,
    c.marketing_opt_in,
    c.email_domain,
    COALESCE(o.orders_total, 0)        AS orders_total,
    COALESCE(o.revenue_total, 0)       AS revenue_total,
    COALESCE(o.avg_order_value, 0)     AS avg_order_value,
    o.first_order_ts,
    o.last_order_ts,
    COALESCE(o.returns_total, 0)       AS returns_total,
    COALESCE(o.avg_discount_pct, 0)    AS avg_discount_pct,
    COALESCE(o.avg_shipping_days, 0)   AS avg_shipping_days,
    COALESCE(o.categories_bought, 0)   AS categories_bought,
    COALESCE(o.orders_30d, 0)          AS orders_30d,
    COALESCE(o.orders_90d, 0)          AS orders_90d,
    COALESCE(o.orders_prev_90d, 0)     AS orders_prev_90d,
    COALESCE(o.revenue_90d, 0)         AS revenue_90d,
    COALESCE(o.revenue_prev_90d, 0)    AS revenue_prev_90d,
    COALESCE(t.tickets_total, 0)       AS tickets_total,
    COALESCE(t.avg_sentiment, 0)       AS avg_sentiment,
    COALESCE(t.avg_resolution_hours, 0) AS avg_resolution_hours,
    t.last_ticket_at
FROM customers c
LEFT JOIN (
    SELECT
        customer_id,
        COUNT(*)                                             AS orders_total,
        SUM(CASE WHEN is_refund = 0 THEN gross_amount ELSE 0 END) AS revenue_total,
        AVG(CASE WHEN is_refund = 0 THEN gross_amount END)   AS avg_order_value,
        MIN(order_ts)                                        AS first_order_ts,
        MAX(order_ts)                                        AS last_order_ts,
        SUM(returned)                                        AS returns_total,
        AVG(discount_pct)                                    AS avg_discount_pct,
        AVG(shipping_days)                                   AS avg_shipping_days,
        COUNT(DISTINCT category)                             AS categories_bought,
        SUM(CASE WHEN order_ts >= :d30 THEN 1 ELSE 0 END)    AS orders_30d,
        SUM(CASE WHEN order_ts >= :d90 THEN 1 ELSE 0 END)    AS orders_90d,
        SUM(CASE WHEN order_ts >= :d180 AND order_ts < :d90 THEN 1 ELSE 0 END) AS orders_prev_90d,
        SUM(CASE WHEN order_ts >= :d90 AND is_refund = 0 THEN gross_amount ELSE 0 END) AS revenue_90d,
        SUM(CASE WHEN order_ts >= :d180 AND order_ts < :d90 AND is_refund = 0 THEN gross_amount ELSE 0 END) AS revenue_prev_90d
    FROM orders
    WHERE order_ts <= :cutoff
    GROUP BY customer_id
) o ON o.customer_id = c.customer_id
LEFT JOIN (
    SELECT
        customer_id,
        COUNT(*)                  AS tickets_total,
        AVG(sentiment_score)      AS avg_sentiment,
        AVG(resolution_hours)     AS avg_resolution_hours,
        MAX(created_at)           AS last_ticket_at
    FROM support_tickets
    WHERE created_at <= :cutoff
    GROUP BY customer_id
) t ON t.customer_id = c.customer_id
"""


def _prepare_for_sqlite(frame: pd.DataFrame, table: str) -> pd.DataFrame:
    """Convert datetimes to ISO strings so SQLite comparisons stay lexicographic."""
    out = frame.copy()
    for column in DATETIME_COLUMNS.get(table, []):
        if column in out and pd.api.types.is_datetime64_any_dtype(out[column]):
            out[column] = out[column].dt.strftime("%Y-%m-%d %H:%M:%S")
    # SQLite cannot store pandas nullable booleans / strings directly.
    for column in out.columns:
        if str(out[column].dtype) in {"boolean", "string"}:
            out[column] = out[column].astype(object)
    return out


def build_warehouse(tables: dict[str, pd.DataFrame], cfg: Config | None = None) -> Path:
    """Write the clean tables into SQLite (replacing any previous contents)."""
    cfg = cfg or load_config()
    db_path = cfg.path("warehouse", create=True)
    engine = get_engine(db_path)

    with engine.begin() as connection:
        for table, frame in tables.items():
            connection.execute(text(f"DROP TABLE IF EXISTS {table}"))
            _prepare_for_sqlite(frame, table).to_sql(table, connection, index=False, if_exists="replace")
            count = connection.execute(text(f"SELECT COUNT(*) FROM {table}")).scalar()
            LOGGER.info("warehouse: %-16s %6d rows", table, int(count or 0))
    return db_path


def create_customer_base(cfg: Config | None = None) -> pd.DataFrame:
    """Run the SQL aggregation that produces one row per customer."""
    cfg = cfg or load_config()
    cutoff = pd.Timestamp(cfg.cutoff_date)
    db_path = cfg.path("warehouse")

    params = {
        "cutoff": cutoff.strftime("%Y-%m-%d %H:%M:%S"),
        "d30": (cutoff - timedelta(days=30)).strftime("%Y-%m-%d %H:%M:%S"),
        "d90": (cutoff - timedelta(days=90)).strftime("%Y-%m-%d %H:%M:%S"),
        "d180": (cutoff - timedelta(days=180)).strftime("%Y-%m-%d %H:%M:%S"),
    }

    engine = get_engine(db_path)
    with engine.begin() as connection:
        for statement in [s.strip() for s in CUSTOMER_BASE_SQL.split(";") if s.strip()]:
            connection.execute(text(statement), params)

    frame = read_sql("SELECT * FROM customer_base", db_path)
    LOGGER.info("customer_base built: %d customers", len(frame))
    return frame


def read_customer_base(cfg: Config | None = None) -> pd.DataFrame:
    """Read ``customer_base`` and restore datetime dtypes."""
    cfg = cfg or load_config()
    frame = read_sql("SELECT * FROM customer_base", cfg.path("warehouse"))
    for column in ("signup_date", "first_order_ts", "last_order_ts", "last_ticket_at"):
        if column in frame:
            frame[column] = pd.to_datetime(frame[column], errors="coerce")
    frame["marketing_opt_in"] = frame["marketing_opt_in"].astype(bool)
    return frame


def table_counts(cfg: Config | None = None) -> pd.DataFrame:
    """Row counts for every warehouse table (used by the dashboard)."""
    cfg = cfg or load_config()
    db_path = cfg.path("warehouse")
    engine = get_engine(db_path)
    rows: list[dict[str, Any]] = []
    with engine.connect() as connection:
        tables = [r[0] for r in connection.execute(text("SELECT name FROM sqlite_master WHERE type='table'"))]
        for table in sorted(tables):
            count = connection.execute(text(f"SELECT COUNT(*) FROM {table}")).scalar()
            rows.append({"table": table, "rows": int(count or 0)})
    return pd.DataFrame(rows)
