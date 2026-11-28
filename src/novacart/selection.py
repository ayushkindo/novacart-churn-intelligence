"""Feature selection and dimensionality reduction - Unit 4, Sessions 36-41.

All functions operate on the **transformed** matrix produced by the fitted
preprocessor, which is where selection actually happens in a pipeline. The
mapping back to raw columns is reported alongside so results stay explainable.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import RFE, f_classif, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE

from .logging_utils import get_logger

LOGGER = get_logger(__name__)


def transformed_matrix(pipeline: Any, X: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Apply the fitted preprocessor and return (matrix, feature names)."""
    preprocessor = pipeline.named_steps["prep"]
    matrix = preprocessor.transform(X)
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()
    names = list(preprocessor.get_feature_names_out())
    return np.asarray(matrix), names


def filter_methods(
    matrix: np.ndarray,
    y: pd.Series | np.ndarray,
    names: list[str],
    sample: int = 4000,
    top: int = 30,
    random_state: int = 42,
) -> pd.DataFrame:
    """Mutual information and ANOVA F-score for every transformed feature."""
    rng = np.random.default_rng(random_state)
    if len(matrix) > sample:
        index = rng.choice(len(matrix), size=sample, replace=False)
        subset, labels = matrix[index], np.asarray(y)[index]
    else:
        subset, labels = matrix, np.asarray(y)

    LOGGER.info("computing mutual information on %d rows x %d features", *subset.shape)
    mi = mutual_info_classif(subset, labels, random_state=random_state, discrete_features=False)
    f_score, p_value = f_classif(subset, labels)

    frame = pd.DataFrame(
        {
            "feature": names,
            "mutual_information": np.round(mi, 5),
            "f_score": np.round(f_score, 3),
            "p_value": p_value,
        }
    )
    frame["mi_rank"] = frame["mutual_information"].rank(ascending=False).astype(int)
    frame["f_rank"] = frame["f_score"].rank(ascending=False).astype(int)
    return frame.sort_values("mutual_information", ascending=False).head(top).reset_index(drop=True)


def rfe_selection(
    matrix: np.ndarray,
    y: pd.Series | np.ndarray,
    names: list[str],
    n_features: int = 25,
    sample: int = 3000,
    random_state: int = 42,
) -> pd.DataFrame:
    """Recursive feature elimination with a linear estimator."""
    rng = np.random.default_rng(random_state)
    if len(matrix) > sample:
        index = rng.choice(len(matrix), size=sample, replace=False)
        subset, labels = matrix[index], np.asarray(y)[index]
    else:
        subset, labels = matrix, np.asarray(y)

    estimator = LogisticRegression(max_iter=1000, solver="liblinear")
    step = max(1, (subset.shape[1] - n_features) // 12 or 1)
    selector = RFE(estimator, n_features_to_select=n_features, step=step)
    selector.fit(subset, labels)

    frame = pd.DataFrame(
        {
            "feature": names,
            "selected": selector.support_,
            "rank": selector.ranking_,
        }
    )
    return frame.sort_values(["selected", "rank"], ascending=[False, True]).reset_index(drop=True)


def tree_importance(
    pipeline: Any,
    names: list[str],
    top: int = 25,
) -> pd.DataFrame:
    """Impurity-based importance from the fitted tree ensemble."""
    model = pipeline.named_steps["model"]
    if not hasattr(model, "feature_importances_"):
        raise ValueError("The fitted model does not expose feature_importances_.")
    importances = model.feature_importances_
    frame = pd.DataFrame({"feature": names, "importance": importances})
    frame["importance_pct"] = (100 * frame["importance"] / max(frame["importance"].sum(), 1e-9)).round(2)
    return frame.sort_values("importance", ascending=False).head(top).reset_index(drop=True)


def pca_analysis(matrix: np.ndarray, n_components: int = 15) -> tuple[pd.DataFrame, np.ndarray]:
    """Explained variance per component plus the projected coordinates."""
    components = min(n_components, matrix.shape[1], matrix.shape[0])
    pca = PCA(n_components=components, random_state=42)
    projected = pca.fit_transform(matrix)
    frame = pd.DataFrame(
        {
            "component": [f"PC{i + 1}" for i in range(components)],
            "explained_variance": pca.explained_variance_ratio_,
            "cumulative": np.cumsum(pca.explained_variance_ratio_),
        }
    )
    frame["explained_variance"] = frame["explained_variance"].round(4)
    frame["cumulative"] = frame["cumulative"].round(4)
    return frame, projected


def tsne_embedding(
    matrix: np.ndarray,
    y: pd.Series | np.ndarray,
    sample: int = 1500,
    perplexity: float = 30.0,
    random_state: int = 42,
) -> pd.DataFrame:
    """Two-dimensional t-SNE projection coloured by the label."""
    rng = np.random.default_rng(random_state)
    if len(matrix) > sample:
        index = rng.choice(len(matrix), size=sample, replace=False)
        subset, labels = matrix[index], np.asarray(y)[index]
    else:
        subset, labels = matrix, np.asarray(y)

    LOGGER.info("running t-SNE on %d rows x %d features", *subset.shape)
    projection = TSNE(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto",
        random_state=random_state,
        max_iter=750,
    ).fit_transform(subset)
    return pd.DataFrame({"x": projection[:, 0], "y": projection[:, 1], "churned": labels})


def umap_embedding(
    matrix: np.ndarray,
    y: pd.Series | np.ndarray,
    sample: int = 1500,
    random_state: int = 42,
) -> pd.DataFrame | None:
    """Optional UMAP projection; returns ``None`` when umap-learn is absent."""
    try:
        import umap  # type: ignore
    except ImportError:
        LOGGER.warning("umap-learn not installed - skipping UMAP projection")
        return None

    rng = np.random.default_rng(random_state)
    if len(matrix) > sample:
        index = rng.choice(len(matrix), size=sample, replace=False)
        subset, labels = matrix[index], np.asarray(y)[index]
    else:
        subset, labels = matrix, np.asarray(y)

    projection = umap.UMAP(n_components=2, random_state=random_state, n_neighbors=25).fit_transform(subset)
    return pd.DataFrame({"x": projection[:, 0], "y": projection[:, 1], "churned": labels})


def selection_summary(
    filter_frame: pd.DataFrame,
    rfe_frame: pd.DataFrame,
    importance_frame: pd.DataFrame,
) -> pd.DataFrame:
    """Compare the three selection strategies on their overlap."""
    mi_top = set(filter_frame.head(25)["feature"])
    rfe_top = set(rfe_frame[rfe_frame["selected"]]["feature"])
    tree_top = set(importance_frame.head(25)["feature"])
    return pd.DataFrame(
        [
            {"method": "mutual information", "features": len(mi_top)},
            {"method": "RFE", "features": len(rfe_top)},
            {"method": "tree importance", "features": len(tree_top)},
            {"method": "MI ∩ RFE", "features": len(mi_top & rfe_top)},
            {"method": "MI ∩ tree", "features": len(mi_top & tree_top)},
            {"method": "all three", "features": len(mi_top & rfe_top & tree_top)},
        ]
    )
