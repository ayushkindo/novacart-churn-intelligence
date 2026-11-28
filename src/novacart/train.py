"""Model training, cross-validation and experiment tracking - Unit 4.

Three candidate models are compared with stratified 5-fold cross-validation.
Thresholds are tuned on **out-of-fold** predictions (never on the test set) and
the champion is selected on PR-AUC, the right metric for a 10%-positive problem.

Every run is logged to MLflow (params, metrics, fold table, plots, model
artifact) so experiments are reproducible and comparable.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from . import __version__
from .config import Config, load_config
from .evaluate import (
    best_f1_threshold,
    evaluate_binary,
    lift_table,
    plot_calibration,
    plot_confusion,
    plot_pr_curve,
    plot_roc_curve,
)
from .features.build import ALL_FEATURES
from .logging_utils import banner, get_logger
from .pipelines import MODEL_NAMES, build_model_pipeline

LOGGER = get_logger(__name__)

# skops refuses to serialise these by default; the project controls the
# environment, so they are explicitly trusted here (documented in the README).
SKOPS_TRUSTED_TYPES = [
    "imblearn.over_sampling._smote.base.SMOTE",
    "imblearn.pipeline.Pipeline",
    "numpy.dtype",
    "numpy.ndarray",
    "numpy.float64",
    "sklearn.tree._tree.Tree",
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
    "sklearn.compose._column_transformer.ColumnTransformer",
    "sklearn.pipeline.Pipeline",
    "sklearn.preprocessing._encoders.OneHotEncoder",
    "sklearn.impute._base.SimpleImputer",
    "sklearn.preprocessing._data.StandardScaler",
    "sklearn.preprocessing._data.RobustScaler",
    "sklearn.feature_extraction.text.TfidfVectorizer",
    "sklearn.preprocessing._function_transformer.FunctionTransformer",
    "scipy.sparse._csr.csr_matrix",
    "scipy.sparse._csc.csc_matrix",
]


@dataclass
class ModelResult:
    name: str
    threshold: float
    fold_metrics: pd.DataFrame
    oof_metrics: dict[str, float]
    test_metrics: dict[str, float]
    fit_seconds: float
    artifacts: list[Path] = field(default_factory=list)
    model: Any = None

    def summary_row(self) -> dict[str, Any]:
        folds = self.fold_metrics
        return {
            "model": self.name,
            "cv_roc_auc": round(folds["roc_auc"].mean(), 4),
            "cv_roc_auc_std": round(folds["roc_auc"].std(), 4),
            "cv_pr_auc": round(folds["pr_auc"].mean(), 4),
            "cv_pr_auc_std": round(folds["pr_auc"].std(), 4),
            "cv_f1": round(folds["f1"].mean(), 4),
            "cv_precision": round(folds["precision"].mean(), 4),
            "cv_recall": round(folds["recall"].mean(), 4),
            "threshold": round(self.threshold, 4),
            "test_roc_auc": round(self.test_metrics["roc_auc"], 4),
            "test_pr_auc": round(self.test_metrics["pr_auc"], 4),
            "test_f1": round(self.test_metrics["f1"], 4),
            "test_precision": round(self.test_metrics["precision"], 4),
            "test_recall": round(self.test_metrics["recall"], 4),
            "test_brier": round(self.test_metrics["brier"], 4),
            "fit_seconds": round(self.fit_seconds, 1),
        }


def load_dataset(cfg: Config | None = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    path = cfg.path("processed") / "modeling_dataset.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python -m novacart.cli run --stage features` first."
        )
    frame = pd.read_parquet(path)
    LOGGER.info("loaded modelling dataset: %d rows x %d columns", *frame.shape)
    return frame


def split_dataset(
    dataset: pd.DataFrame, cfg: Config | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified train/test split on the churn label."""
    cfg = cfg or load_config()
    target = cfg.target
    features = [column for column in ALL_FEATURES if column in dataset.columns]
    X = dataset[features]
    y = dataset[target]
    return train_test_split(
        X,
        y,
        test_size=float(cfg.get("modeling.test_size", 0.2)),
        stratify=y,
        random_state=int(cfg.get("modeling.random_state", 42)),
    )


def _cross_validate(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cfg: Config,
    use_smote: bool,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Out-of-fold predictions plus a per-fold metric table."""
    folds = int(cfg.get("modeling.cv_folds", 5))
    splitter = StratifiedKFold(
        n_splits=folds, shuffle=True, random_state=int(cfg.get("modeling.random_state", 42))
    )
    oof = np.zeros(len(X_train), dtype=float)
    rows: list[dict[str, Any]] = []

    for fold, (train_idx, valid_idx) in enumerate(splitter.split(X_train, y_train), start=1):
        pipeline = build_model_pipeline(model_name, cfg, use_smote=use_smote)
        pipeline.fit(X_train.iloc[train_idx], y_train.iloc[train_idx])
        probabilities = pipeline.predict_proba(X_train.iloc[valid_idx])[:, 1]
        oof[valid_idx] = probabilities
        metrics = evaluate_binary(y_train.iloc[valid_idx], probabilities, threshold=0.5)
        metrics["fold"] = fold
        rows.append(metrics)
        LOGGER.info(
            "  fold %d/%d  auc=%.4f  pr_auc=%.4f  f1=%.3f",
            fold,
            folds,
            metrics["roc_auc"],
            metrics["pr_auc"],
            metrics["f1"],
        )
    return oof, pd.DataFrame(rows)


def _mlflow_setup(cfg: Config):
    """Point MLflow at a local SQLite store (supports the model registry)."""
    import mlflow

    tracking_dir = (cfg.root / "mlruns").resolve()
    tracking_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{(tracking_dir / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("novacart-churn")
    return mlflow


def _log_mlflow(
    cfg: Config,
    result: ModelResult,
    model_path: Path,
    n_train: int,
    use_smote: bool,
) -> dict[str, Any]:
    """Log one experiment run; failures are reported, never fatal."""
    status: dict[str, Any] = {"logged": False, "registry": False, "run_id": None}
    try:
        mlflow = _mlflow_setup(cfg)
        with mlflow.start_run(run_name=f"{result.name}{'_smote' if use_smote else ''}") as run:
            mlflow.log_params(
                {
                    "model": result.name,
                    "smote": use_smote,
                    "threshold": round(result.threshold, 4),
                    "train_rows": n_train,
                    "features": len(ALL_FEATURES),
                    "seed": cfg.get("modeling.random_state", 42),
                    "cutoff_date": cfg.cutoff_date,
                    "package_version": __version__,
                }
            )
            mlflow.log_metrics({f"cv_{k}": v for k, v in result.oof_metrics.items() if isinstance(v, (int, float))})
            mlflow.log_metrics({f"test_{k}": v for k, v in result.test_metrics.items() if isinstance(v, (int, float))})
            for artifact in result.artifacts:
                if artifact.exists():
                    mlflow.log_artifact(str(artifact), artifact_path="plots")
            mlflow.log_artifact(str(model_path), artifact_path="model_file")
            result.fold_metrics.to_csv(model_path.parent / "fold_metrics.csv", index=False)
            mlflow.log_artifact(str(model_path.parent / "fold_metrics.csv"), artifact_path="metrics")

            try:
                mlflow.sklearn.log_model(
                    result.model, name="model", skops_trusted_types=SKOPS_TRUSTED_TYPES
                )
                mlflow.register_model(f"runs:/{run.info.run_id}/model", "NovaCartChurn")
                status["registry"] = True
                LOGGER.info("model registered as NovaCartChurn")
            except Exception as error:  # pragma: no cover - optional registry
                LOGGER.warning("model registry step skipped: %s", error)

            status["logged"] = True
            status["run_id"] = run.info.run_id
            LOGGER.info("MLflow run logged: %s", run.info.run_id)
    except Exception as error:  # pragma: no cover - MLflow is optional
        LOGGER.warning("MLflow logging skipped: %s", error)
    return status


def train_models(
    cfg: Config | None = None,
    models: list[str] | None = None,
    use_smote: bool | None = None,
    log_mlflow: bool = True,
) -> dict[str, Any]:
    """Train, evaluate, persist and track every candidate model."""
    cfg = cfg or load_config()
    models = models or MODEL_NAMES
    if use_smote is None:
        use_smote = bool(cfg.get("modeling.smote", True))

    banner(LOGGER, f"Training {len(models)} model(s) | SMOTE={use_smote}")
    dataset = load_dataset(cfg)
    X_train, X_test, y_train, y_test = split_dataset(dataset, cfg)
    LOGGER.info(
        "train=%d (%.2f%% churn)  test=%d (%.2f%% churn)",
        len(X_train),
        100 * y_train.mean(),
        len(X_test),
        100 * y_test.mean(),
    )

    figures = cfg.path("figures", create=True)
    models_dir = cfg.path("models", create=True)
    results: dict[str, ModelResult] = {}

    for name in models:
        LOGGER.info("-" * 70)
        LOGGER.info("training %s", name)
        started = time.perf_counter()
        oof, fold_table = _cross_validate(name, X_train, y_train, cfg, use_smote)
        threshold, _ = best_f1_threshold(y_train, oof)
        oof_metrics = evaluate_binary(y_train, oof, threshold)

        final = build_model_pipeline(name, cfg, use_smote=use_smote)
        final.fit(X_train, y_train)
        test_prob = final.predict_proba(X_test)[:, 1]
        test_metrics = evaluate_binary(y_test, test_prob, threshold)
        elapsed = time.perf_counter() - started

        artifacts = [
            plot_confusion(y_test, test_prob, threshold, figures / f"{name}_confusion.png", f"{name} confusion matrix"),
            plot_pr_curve(y_test, test_prob, figures / f"{name}_pr_curve.png", name),
            plot_roc_curve(y_test, test_prob, figures / f"{name}_roc_curve.png", name),
            plot_calibration(y_test, test_prob, figures / f"{name}_calibration.png"),
        ]
        lift_table(y_test, test_prob).to_csv(figures.parent / f"{name}_lift.csv", index=False)

        model_path = models_dir / f"{name}.joblib"
        joblib.dump(final, model_path)

        result = ModelResult(
            name=name,
            threshold=float(threshold),
            fold_metrics=fold_table,
            oof_metrics=oof_metrics,
            test_metrics=test_metrics,
            fit_seconds=elapsed,
            artifacts=artifacts,
            model=final,
        )
        results[name] = result
        LOGGER.info(
            "%s: test roc_auc=%.4f pr_auc=%.4f f1=%.3f recall=%.3f @ threshold=%.3f (%.1fs)",
            name,
            test_metrics["roc_auc"],
            test_metrics["pr_auc"],
            test_metrics["f1"],
            test_metrics["recall"],
            threshold,
            elapsed,
        )

    comparison = pd.DataFrame([r.summary_row() for r in results.values()]).sort_values(
        "cv_pr_auc", ascending=False
    )
    comparison.to_csv(cfg.path("reports") / "model_comparison.csv", index=False)

    primary = cfg.get("modeling.primary_metric", "pr_auc")
    champion_name = comparison.iloc[0]["model"]
    champion = results[champion_name]
    LOGGER.info("champion selected on %s: %s", primary, champion_name)

    # Persist the champion as the deployable artifact.
    champion_path = models_dir / "churn_pipeline.joblib"
    joblib.dump(champion.model, champion_path)
    metadata = {
        "model_name": champion.name,
        "package_version": __version__,
        "trained_at": pd.Timestamp.utcnow().isoformat(timespec="seconds"),
        "cutoff_date": cfg.cutoff_date,
        "label_window_days": cfg.get("project.label_window_days", 90),
        "decision_threshold": round(champion.threshold, 4),
        "features": ALL_FEATURES,
        "n_features": len(ALL_FEATURES),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "churn_rate_train": round(float(y_train.mean()), 4),
        "metrics": {k: round(v, 4) for k, v in champion.test_metrics.items() if isinstance(v, (int, float))},
        "cv_metrics": {k: round(float(v), 4) for k, v in champion.fold_metrics.mean(numeric_only=True).items()},
        "smote": bool(use_smote),
        "seed": cfg.get("modeling.random_state", 42),
    }
    (models_dir / "churn_pipeline_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    tracking: dict[str, Any] = {}
    if log_mlflow:
        for name, result in results.items():
            tracking[name] = _log_mlflow(
                cfg, result, models_dir / f"{name}.joblib", len(X_train), bool(use_smote)
            )

    summary = {
        "champion": champion_name,
        "threshold": champion.threshold,
        "comparison": comparison,
        "results": results,
        "metadata": metadata,
        "tracking": tracking,
        "model_path": champion_path,
    }
    LOGGER.info("champion artifact written to %s", champion_path)
    return summary
