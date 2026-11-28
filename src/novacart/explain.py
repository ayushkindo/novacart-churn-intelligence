"""Model explainability - permutation importance and SHAP.

Business stakeholders do not accept "the model says so". These helpers turn a
fitted pipeline into a ranked list of drivers that a retention team can act on.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from .logging_utils import get_logger

LOGGER = get_logger(__name__)


def permutation_table(
    pipeline: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    n_repeats: int = 5,
    top: int = 20,
    random_state: int = 42,
) -> pd.DataFrame:
    """Drop in PR-AUC when each *raw* input column is shuffled."""
    sample = min(len(X_test), 3000)
    X_sample = X_test.iloc[:sample]
    y_sample = y_test.iloc[:sample]

    result = permutation_importance(
        pipeline,
        X_sample,
        y_sample,
        scoring="average_precision",
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=-1,
    )
    frame = pd.DataFrame(
        {
            "feature": X_sample.columns,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    )
    frame["importance_mean"] = frame["importance_mean"].round(5)
    frame["importance_std"] = frame["importance_std"].round(5)
    return frame.sort_values("importance_mean", ascending=False).head(top).reset_index(drop=True)


def shap_table(
    pipeline: Any,
    X_sample: pd.DataFrame,
    top: int = 20,
    max_rows: int = 500,
) -> pd.DataFrame | None:
    """Mean absolute SHAP value per transformed feature (tree models only)."""
    try:
        import shap
    except ImportError:  # pragma: no cover - optional dependency
        LOGGER.warning("shap not installed - skipping SHAP analysis")
        return None

    model = pipeline.named_steps["model"]
    preprocessor = pipeline.named_steps["prep"]
    if not hasattr(model, "feature_importances_"):
        LOGGER.warning("SHAP skipped: estimator is not tree-based")
        return None

    subset = X_sample.iloc[:max_rows]
    matrix = preprocessor.transform(subset)
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()
    names = list(preprocessor.get_feature_names_out())

    try:
        explainer = shap.TreeExplainer(model)
        values = explainer.shap_values(matrix)
        if isinstance(values, list):
            values = values[-1]
        values = np.asarray(values)
        if values.ndim == 3:  # (rows, features, classes)
            values = values[:, :, -1]
    except Exception as error:  # pragma: no cover - model specific
        LOGGER.warning("SHAP failed: %s", error)
        return None

    frame = pd.DataFrame(
        {
            "feature": names,
            "mean_abs_shap": np.abs(values).mean(axis=0),
        }
    )
    frame["mean_abs_shap"] = frame["mean_abs_shap"].round(5)
    return frame.sort_values("mean_abs_shap", ascending=False).head(top).reset_index(drop=True)
