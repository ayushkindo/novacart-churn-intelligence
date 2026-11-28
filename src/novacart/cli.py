"""Command-line entry point.

Examples
--------
Run everything::

    python -m novacart.cli --stage all

Run a single stage::

    python -m novacart.cli --stage clean

Skip MLflow (useful on a slow laptop)::

    python -m novacart.cli --stage train --no-mlflow
"""

from __future__ import annotations

import argparse
import sys
import time
from typing import Sequence

from .config import load_config
from .logging_utils import get_logger
from .pipeline import run_all, run_clean, run_features, run_generate, run_train, run_warehouse

LOGGER = get_logger(__name__)

STAGE_CHOICES = ["all", "generate", "clean", "warehouse", "features", "train"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="novacart",
        description="NovaCart churn intelligence pipeline",
    )
    parser.add_argument("--stage", choices=STAGE_CHOICES, default="all", help="Pipeline stage to run.")
    parser.add_argument("--no-mlflow", action="store_true", help="Disable MLflow tracking.")
    parser.add_argument(
        "--models",
        nargs="*",
        default=None,
        help="Subset of models to train (logistic_regression, random_forest, hist_gradient_boosting).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config()
    started = time.perf_counter()

    if args.stage == "all":
        run_all(cfg, log_mlflow=not args.no_mlflow)
    elif args.stage == "generate":
        run_generate(cfg)
    elif args.stage == "clean":
        run_clean(cfg)
    elif args.stage == "warehouse":
        run_warehouse(cfg)
    elif args.stage == "features":
        run_features(cfg)
    elif args.stage == "train":
        run_train(cfg, models=args.models, log_mlflow=not args.no_mlflow)

    LOGGER.info("stage '%s' finished in %.1fs", args.stage, time.perf_counter() - started)
    return 0


if __name__ == "__main__":
    sys.exit(main())
