"""Scaling demonstration with Dask - Unit 4, Session 45.

pandas loads a file into RAM; Dask partitions it and computes lazily. The point
of this module is not speed on an 8 MB file (there is none) but to show the API
shape and where the cost actually sits: ``.compute()`` is the trigger.
"""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

from .config import Config, load_config
from .logging_utils import get_logger

LOGGER = get_logger(__name__)


def benchmark(cfg: Config | None = None, blocksize: str = "2MB") -> pd.DataFrame:
    """Compare a pandas groupby against the equivalent Dask computation."""
    cfg = cfg or load_config()
    csv_path = cfg.path("raw") / "orders.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing {csv_path}; run the generate stage first.")

    # pandas baseline
    started = time.perf_counter()
    pandas_frame = pd.read_csv(csv_path)
    pandas_result = (
        pandas_frame.groupby("category")["gross_amount"].agg(["count", "mean", "sum"]).round(2)
    )
    pandas_seconds = time.perf_counter() - started

    # Dask equivalent
    import dask.dataframe as dd

    started = time.perf_counter()
    dask_frame = dd.read_csv(csv_path.as_posix(), blocksize=blocksize, assume_missing=True)
    partitions = dask_frame.npartitions
    dask_result = (
        dask_frame.groupby("category")["gross_amount"].agg(["count", "mean", "sum"]).compute().round(2)
    )
    dask_seconds = time.perf_counter() - started

    LOGGER.info("pandas: %.2fs | dask (%d partitions): %.2fs", pandas_seconds, partitions, dask_seconds)

    return pd.DataFrame(
        [
            {
                "engine": "pandas",
                "rows": len(pandas_frame),
                "partitions": 1,
                "seconds": round(pandas_seconds, 3),
                "memory_note": "entire file in RAM",
            },
            {
                "engine": "dask",
                "rows": int(len(dask_frame)),
                "partitions": int(partitions),
                "seconds": round(dask_seconds, 3),
                "memory_note": "lazy partitions, .compute() triggers work",
            },
        ]
    )


def aggregate_equivalence(cfg: Config | None = None) -> pd.DataFrame:
    """Verify that Dask and pandas produce the same groupby result."""
    cfg = cfg or load_config()
    csv_path: Path = cfg.path("raw") / "orders.csv"
    import dask.dataframe as dd

    pandas_result = (
        pd.read_csv(csv_path).groupby("category")["gross_amount"].mean().round(2).sort_index()
    )
    dask_result = (
        dd.read_csv(csv_path.as_posix(), blocksize="2MB", assume_missing=True)
        .groupby("category")["gross_amount"]
        .mean()
        .compute()
        .round(2)
        .sort_index()
    )
    comparison = pd.DataFrame({"pandas": pandas_result, "dask": dask_result})
    comparison["difference"] = (comparison["pandas"] - comparison["dask"]).abs().round(6)
    return comparison.reset_index()
