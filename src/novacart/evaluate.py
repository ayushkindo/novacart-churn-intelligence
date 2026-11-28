"""Model evaluation utilities - Unit 4, Session 44 support code.

Churn is an imbalanced ranking problem, so accuracy is the wrong headline
metric. This module reports ROC-AUC, PR-AUC (average precision), precision /
recall at a chosen threshold, Brier score and a decile lift table.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless rendering for CI / report generation
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from .logging_utils import get_logger

LOGGER = get_logger(__name__)

PALETTE = {
    "navy": "#042148",
    "blue": "#0070c0",
    "amber": "#e9a227",
    "green": "#1f8a70",
    "red": "#c0392b",
    "grey": "#8a94a6",
}


def evaluate_binary(y_true: pd.Series | np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    """Compute the full metric set for one probability vector."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "log_loss": float(log_loss(y_true, np.clip(y_prob, 1e-6, 1 - 1e-6))),
        "threshold": float(threshold),
        "true_positive": int(tp),
        "false_positive": int(fp),
        "true_negative": int(tn),
        "false_negative": int(fn),
        "support": int(len(y_true)),
        "positive_rate": float(y_true.mean()),
    }


def best_f1_threshold(y_true: pd.Series | np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
    """Threshold that maximises F1 on the supplied probabilities."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) > 0,
    )
    best = int(np.argmax(f1[:-1])) if len(thresholds) else 0
    threshold = float(thresholds[best]) if len(thresholds) else 0.5
    return threshold, float(f1[best])


def confusion_frame(y_true, y_pred) -> pd.DataFrame:
    """Confusion matrix as a labelled DataFrame."""
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return pd.DataFrame(
        matrix,
        index=["actual_retained", "actual_churned"],
        columns=["pred_retained", "pred_churned"],
    )


def lift_table(y_true: pd.Series | np.ndarray, y_prob: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """Decile lift: how much churn concentrates in the top-scored deciles."""
    frame = pd.DataFrame({"y": np.asarray(y_true).astype(int), "p": np.asarray(y_prob)})
    frame["decile"] = pd.qcut(frame["p"].rank(method="first", ascending=False), bins, labels=False) + 1
    base_rate = frame["y"].mean()
    table = (
        frame.groupby("decile")
        .agg(customers=("y", "size"), churners=("y", "sum"), mean_score=("p", "mean"))
        .reset_index()
    )
    table["churn_rate"] = (table["churners"] / table["customers"]).round(4)
    table["lift"] = (table["churn_rate"] / base_rate).round(2)
    table["cumulative_churners"] = table["churners"].cumsum()
    table["cumulative_capture_pct"] = (
        100 * table["cumulative_churners"] / max(table["churners"].sum(), 1)
    ).round(1)
    return table


def calibration_frame(y_true, y_prob, bins: int = 8) -> pd.DataFrame:
    """Observed vs predicted churn probability per bin."""
    observed, predicted = calibration_curve(y_true, y_prob, n_bins=bins, strategy="quantile")
    return pd.DataFrame({"predicted": predicted, "observed": observed})


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def _save(fig, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def plot_confusion(y_true, y_prob, threshold: float, path: str | Path, title: str = "Confusion matrix") -> Path:
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.4, 3.8))
    ax.imshow(matrix, cmap="Blues")
    labels = [["TN", "FP"], ["FN", "TP"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{labels[i][j]}\n{matrix[i, j]:,}", ha="center", va="center",
                    color="white" if matrix[i, j] > matrix.max() / 2 else PALETTE["navy"], fontsize=12)
    ax.set_xticks([0, 1], ["Predicted retained", "Predicted churned"])
    ax.set_yticks([0, 1], ["Actual retained", "Actual churned"])
    ax.set_title(title)
    return _save(fig, path)


def plot_pr_curve(y_true, y_prob, path: str | Path, label: str = "model") -> Path:
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    ap = average_precision_score(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(recall, precision, color=PALETTE["blue"], lw=2, label=f"{label} (AP={ap:.3f})")
    ax.axhline(np.mean(y_true), color=PALETTE["grey"], ls="--", lw=1, label="chance")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-recall curve")
    ax.legend(loc="upper right", frameon=False)
    ax.grid(alpha=0.25)
    return _save(fig, path)


def plot_roc_curve(y_true, y_prob, path: str | Path, label: str = "model") -> Path:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, color=PALETTE["green"], lw=2, label=f"{label} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], color=PALETTE["grey"], ls="--", lw=1, label="chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curve")
    ax.legend(loc="lower right", frameon=False)
    ax.grid(alpha=0.25)
    return _save(fig, path)


def plot_calibration(y_true, y_prob, path: str | Path) -> Path:
    frame = calibration_frame(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.plot([0, 1], [0, 1], ls="--", color=PALETTE["grey"], lw=1)
    ax.plot(frame["predicted"], frame["observed"], marker="o", color=PALETTE["amber"], lw=2)
    ax.set_xlabel("Predicted churn probability")
    ax.set_ylabel("Observed churn rate")
    ax.set_title("Calibration")
    ax.grid(alpha=0.25)
    return _save(fig, path)
