"""Pipeline orchestration: one function per stage, plus ``run_all``.

The CLI is a thin wrapper around these functions, and the notebooks call the
same code. Nothing in the project re-implements a step in a notebook, which is
what makes the workflow reproducible.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from . import acquire, clean, generate_data, validate, versioning, warehouse
from .config import Config, load_config
from .features.build import build_modeling_dataset
from .logging_utils import banner, get_logger
from .registry import model_card
from .train import split_dataset, train_models

LOGGER = get_logger(__name__)

LAUNCH_DATE = pd.Timestamp("2023-07-01")
RAW_TABLES = ("customers", "orders", "products", "support_tickets")


def validation_params(cfg: Config) -> dict[str, Any]:
    return {"cutoff": pd.Timestamp(cfg.cutoff_date), "launch": LAUNCH_DATE}


def _coerce_dates(tables: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Parse date columns so the schema rules can be evaluated on raw data."""
    out: dict[str, pd.DataFrame] = {}
    for name, frame in tables.items():
        copy = frame.copy()
        for column in ("signup_date", "order_ts", "created_at"):
            if column in copy.columns and not pd.api.types.is_datetime64_any_dtype(copy[column]):
                copy[column] = pd.to_datetime(copy[column], errors="coerce", format="mixed")
        out[name] = copy
    return out


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------
def run_generate(cfg: Config | None = None) -> dict[str, Any]:
    """Create the synthetic raw sources and snapshot their hashes."""
    cfg = cfg or load_config()
    banner(LOGGER, "STAGE 1/5 - generate synthetic data")
    generate_data.generate_all(cfg)

    raw_dir = cfg.path("raw")
    files = {path.stem: path for path in sorted(raw_dir.glob("*")) if path.is_file()}
    manifest = versioning.snapshot(files, "raw", cfg, {"seed": cfg.seed, "cutoff": cfg.cutoff_date})
    return {"files": list(files), "manifest": manifest}


def run_clean(cfg: Config | None = None) -> dict[str, Any]:
    """Validate raw data, clean it, validate again and persist parquet files."""
    cfg = cfg or load_config()
    banner(LOGGER, "STAGE 2/5 - clean, transform and validate")
    schema_path = cfg.root / "conf" / "schema.yaml"
    params = validation_params(cfg)

    raw = acquire.load_raw_sources(cfg)
    raw_report = validate.run_validation(_coerce_dates(raw), schema_path, params)
    raw_report.to_html(cfg.path("reports") / "data_quality_raw.html", "Raw data quality (before cleaning)")
    raw_report.to_json(cfg.path("reports") / "data_quality_raw.json")
    LOGGER.info("raw validation: %s", raw_report.summary())

    log = clean.CleaningLog()
    customers = clean.clean_customers(raw["customers"], log)
    orders = clean.clean_orders(raw["orders"], raw["products"], log)
    tickets = clean.clean_tickets(raw["support_tickets"], log)
    products = raw["products"].copy()

    # Referential integrity across tables.
    integrity = [
        validate.check_referential_integrity(orders, customers, "customer_id", "customer_id", "orders", "customers"),
        validate.check_referential_integrity(tickets, customers, "customer_id", "customer_id", "support_tickets", "customers"),
        validate.check_referential_integrity(orders, products, "product_id", "product_id", "orders", "products"),
    ]

    clean_tables = {"customers": customers, "orders": orders, "support_tickets": tickets}
    clean_report = validate.run_validation(clean_tables, schema_path, params)
    clean_report.extend(integrity)
    clean_report.to_html(cfg.path("reports") / "data_quality_clean.html", "Cleaned data quality (after cleaning)")
    clean_report.to_json(cfg.path("reports") / "data_quality_clean.json")
    LOGGER.info("clean validation: %s", clean_report.summary())

    interim = cfg.path("interim", create=True)
    customers.to_parquet(interim / "customers_clean.parquet", index=False)
    orders.to_parquet(interim / "orders_clean.parquet", index=False)
    tickets.to_parquet(interim / "support_tickets_clean.parquet", index=False)
    products.to_parquet(interim / "products_clean.parquet", index=False)

    log.to_frame().to_csv(cfg.path("reports") / "cleaning_log.csv", index=False)

    manifest = versioning.snapshot(
        {
            "customers_clean": customers,
            "orders_clean": orders,
            "support_tickets_clean": tickets,
            "products_clean": products,
        },
        "clean",
        cfg,
        {"rows_removed": log.total("customers") + log.total("orders") + log.total("support_tickets")},
    )

    summary = {
        "raw_report": raw_report,
        "clean_report": clean_report,
        "cleaning_log": log.to_frame(),
        "shapes": {name: frame.shape for name, frame in clean_tables.items()},
        "manifest": manifest,
    }
    if cfg.get("validation.fail_on_error", True) and not clean_report.passed:
        failures = clean_report.errors
        raise RuntimeError(f"Clean data failed {len(failures)} error-level validation rules")
    return summary


def run_warehouse(cfg: Config | None = None) -> dict[str, Any]:
    """Load clean tables into SQLite and build the SQL ``customer_base`` table."""
    cfg = cfg or load_config()
    banner(LOGGER, "STAGE 3/5 - build SQL warehouse")
    interim = cfg.path("interim")
    tables = {
        "customers": pd.read_parquet(interim / "customers_clean.parquet"),
        "orders": pd.read_parquet(interim / "orders_clean.parquet"),
        "products": pd.read_parquet(interim / "products_clean.parquet"),
        "support_tickets": pd.read_parquet(interim / "support_tickets_clean.parquet"),
    }
    db_path = warehouse.build_warehouse(tables, cfg)
    base = warehouse.create_customer_base(cfg)
    counts = warehouse.table_counts(cfg)
    counts.to_csv(cfg.path("reports") / "warehouse_tables.csv", index=False)
    LOGGER.info("customer_base: %d customers x %d columns", *base.shape)
    return {"db_path": db_path, "customer_base": base, "counts": counts}


def run_features(cfg: Config | None = None) -> dict[str, Any]:
    """Engineer features and write the ML-ready dataset."""
    cfg = cfg or load_config()
    banner(LOGGER, "STAGE 4/5 - engineer features")
    dataset, dictionary = build_modeling_dataset(cfg)
    manifest = versioning.snapshot(
        {"modeling_dataset": dataset},
        "features",
        cfg,
        {"features": len(dictionary), "rows": len(dataset)},
    )
    return {"dataset": dataset, "dictionary": dictionary, "manifest": manifest}


def run_train(
    cfg: Config | None = None,
    models: list[str] | None = None,
    log_mlflow: bool = True,
) -> dict[str, Any]:
    """Train candidates, pick a champion and export the artifact."""
    cfg = cfg or load_config()
    banner(LOGGER, "STAGE 5/5 - train, evaluate and track")
    summary = train_models(cfg, models=models, log_mlflow=log_mlflow)

    dataset = pd.read_parquet(cfg.path("processed") / "modeling_dataset.parquet")
    X_train, X_test, y_train, y_test = split_dataset(dataset, cfg)

    from .explain import permutation_table

    importance = permutation_table(summary["results"][summary["champion"]].model, X_test, y_test, n_repeats=3)
    importance.to_csv(cfg.path("reports") / "feature_importance.csv", index=False)

    model_card(summary["metadata"], cfg)
    versioning.snapshot(
        {"churn_pipeline": summary["model_path"]},
        "model",
        cfg,
        {"champion": summary["champion"], "threshold": summary["threshold"]},
    )
    summary["importance"] = importance
    return summary


STAGES = {
    "generate": run_generate,
    "clean": run_clean,
    "warehouse": run_warehouse,
    "features": run_features,
}


def run_all(cfg: Config | None = None, log_mlflow: bool = True) -> dict[str, Any]:
    """Execute every stage in dependency order."""
    cfg = cfg or load_config()
    banner(LOGGER, f"NovaCart pipeline | seed={cfg.seed} | cutoff={cfg.cutoff_date}")
    results: dict[str, Any] = {}
    for name in ("generate", "clean", "warehouse", "features"):
        results[name] = STAGES[name](cfg)
    results["train"] = run_train(cfg, log_mlflow=log_mlflow)
    banner(LOGGER, "Pipeline complete")
    LOGGER.info("champion: %s", results["train"]["champion"])
    LOGGER.info("model:    %s", results["train"]["model_path"])
    return results
