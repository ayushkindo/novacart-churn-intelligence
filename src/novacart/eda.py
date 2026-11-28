"""Automated exploratory data analysis (Unit 2, Sessions 13-18).

Produces a self-contained HTML profile plus the figures used by the notebooks,
dashboard and capstone document. Implemented locally (rather than depending on
``ydata-profiling``) so the report is deterministic, fast and offline-safe; the
API mirrors what an automated profiler gives you: shape, dtypes, missingness,
cardinality, distributions and correlations.
"""

from __future__ import annotations

import base64
import io
from datetime import datetime
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .inspect import profile_frame
from .logging_utils import get_logger

LOGGER = get_logger(__name__)

NAVY = "#042148"
BLUE = "#0070c0"
AMBER = "#e9a227"
GREEN = "#1f8a70"
RED = "#c0392b"
GREY = "#8a94a6"


def _save(fig, path: str | Path, dpi: int = 140) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def _base64(fig) -> str:
    buffer = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buffer, format="png", dpi=120, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


# ---------------------------------------------------------------------------
# Individual figures
# ---------------------------------------------------------------------------
def plot_missingness(frame: pd.DataFrame, path: str | Path | None = None, top: int = 18):
    """Horizontal bar chart of missing-value share per column."""
    missing = (frame.isna().mean() * 100).sort_values(ascending=False).head(top)
    missing = missing[missing > 0]
    fig, ax = plt.subplots(figsize=(7, max(2.4, 0.32 * max(len(missing), 1))))
    if missing.empty:
        ax.text(0.5, 0.5, "No missing values", ha="center", va="center", fontsize=13, color=GREEN)
        ax.axis("off")
    else:
        ax.barh(missing.index[::-1], missing.values[::-1], color=BLUE)
        ax.set_xlabel("% missing")
        ax.set_title("Missing values by column")
        ax.grid(axis="x", alpha=0.25)
    if path:
        return _save(fig, path)
    return _base64(fig)


def plot_correlation(frame: pd.DataFrame, path: str | Path | None = None, method: str = "spearman", top: int = 18):
    """Correlation heatmap of the most variable numeric columns."""
    numeric = frame.select_dtypes(include=[np.number])
    if numeric.shape[1] > top:
        numeric = numeric.loc[:, numeric.std().sort_values(ascending=False).head(top).index]
    correlations = numeric.corr(method=method)
    fig, ax = plt.subplots(figsize=(max(6, 0.55 * len(correlations)), max(5, 0.5 * len(correlations))))
    image = ax.imshow(correlations.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(correlations)), correlations.columns, rotation=90, fontsize=8)
    ax.set_yticks(range(len(correlations)), correlations.columns, fontsize=8)
    ax.set_title(f"{method.title()} correlation")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    if path:
        return _save(fig, path)
    return _base64(fig)


def plot_target_balance(frame: pd.DataFrame, target: str = "churned", path: str | Path | None = None):
    """Class balance with counts and percentages."""
    counts = frame[target].value_counts().sort_index()
    labels = ["Retained", "Churned"]
    colors = [GREEN, RED]
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    bars = ax.bar(labels, counts.values, color=colors)
    for bar, value in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:,}\n({100 * value / len(frame):.1f}%)",
                ha="center", va="bottom", fontsize=10)
    ax.set_ylabel("Customers")
    ax.set_title("Target balance")
    ax.set_ylim(0, counts.max() * 1.25)
    ax.grid(axis="y", alpha=0.25)
    if path:
        return _save(fig, path)
    return _base64(fig)


def plot_monthly_revenue(orders: pd.DataFrame, path: str | Path | None = None):
    """Monthly revenue and order volume (dual axis)."""
    sales = orders[orders["is_refund"] == 0].copy()
    monthly = (
        sales.set_index("order_ts")
        .resample("ME")
        .agg(revenue=("gross_amount", "sum"), orders=("order_id", "count"))
    )
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(monthly.index, monthly["revenue"], width=20, color=BLUE, alpha=0.85, label="Revenue")
    ax.set_ylabel("Revenue")
    ax.set_title("Monthly revenue and order volume")
    ax2 = ax.twinx()
    ax2.plot(monthly.index, monthly["orders"], color=AMBER, lw=2, label="Orders")
    ax2.set_ylabel("Orders")
    ax.grid(alpha=0.2)
    lines = [ax.patches[0], ax2.lines[0]]
    ax.legend(lines, ["Revenue", "Orders"], loc="upper left", frameon=False)
    if path:
        return _save(fig, path)
    return _base64(fig)


def plot_cohort_retention(table: pd.DataFrame, path: str | Path | None = None):
    """Heatmap of retention by signup cohort and month index."""
    pivot = table.pivot_table(index="cohort", columns="month_index", values="retention_pct")
    pivot = pivot.iloc[:, :12]
    fig, ax = plt.subplots(figsize=(9, max(3, 0.4 * len(pivot))))
    image = ax.imshow(pivot.values, cmap="YlGnBu", aspect="auto")
    ax.set_xticks(range(pivot.shape[1]), [f"M+{c}" for c in pivot.columns], fontsize=8)
    ax.set_yticks(range(len(pivot)), [str(i) for i in pivot.index], fontsize=8)
    ax.set_xlabel("Months since first order")
    ax.set_ylabel("Signup cohort")
    ax.set_title("Cohort retention (%)")
    fig.colorbar(image, ax=ax, fraction=0.03, pad=0.02)
    if path:
        return _save(fig, path)
    return _base64(fig)


def plot_distribution(frame: pd.DataFrame, column: str, path: str | Path | None = None, bins: int = 40):
    """Histogram with median marker."""
    series = pd.to_numeric(frame[column], errors="coerce").dropna()
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.hist(series, bins=bins, color=BLUE, alpha=0.85)
    median = series.median()
    ax.axvline(median, color=AMBER, ls="--", lw=1.6, label=f"median = {median:,.2f}")
    ax.set_title(f"Distribution of {column}")
    ax.set_xlabel(column)
    ax.set_ylabel("Frequency")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    if path:
        return _save(fig, path)
    return _base64(fig)


def plot_churn_by(frame: pd.DataFrame, column: str, target: str = "churned", path: str | Path | None = None):
    """Churn rate by category with counts annotated."""
    summary = (
        frame.groupby(column, dropna=False)
        .agg(customers=(target, "size"), churn_rate=(target, "mean"))
        .reset_index()
        .sort_values("churn_rate", ascending=False)
        .head(12)
    )
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    bars = ax.bar(summary[column].astype(str), summary["churn_rate"] * 100, color=BLUE)
    ax.axhline(frame[target].mean() * 100, color=RED, ls="--", lw=1.4, label="overall rate")
    for bar, rate, count in zip(bars, summary["churn_rate"], summary["customers"]):
        ax.text(bar.get_x() + bar.get_width() / 2, rate * 100, f"{rate * 100:.1f}%\n(n={count:,})",
                ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("Churn rate (%)")
    ax.set_title(f"Churn rate by {column}")
    ax.set_ylim(0, max(summary["churn_rate"].max() * 100 * 1.3, 5))
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.2)
    if path:
        return _save(fig, path)
    return _base64(fig)


# ---------------------------------------------------------------------------
# Automated HTML profile
# ---------------------------------------------------------------------------
def automated_profile(
    tables: dict[str, pd.DataFrame],
    output_path: str | Path,
    title: str = "Automated EDA profile",
    target: str | None = None,
) -> Path:
    """Render a single-file HTML profile for one or more tables."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    sections: list[str] = []
    overview_rows: list[str] = []

    for name, frame in tables.items():
        profile = profile_frame(frame, name)
        overview_rows.append(
            f"<tr><td>{name}</td><td class='num'>{profile.rows:,}</td><td class='num'>{profile.columns}</td>"
            f"<td class='num'>{profile.duplicate_rows:,}</td><td class='num'>{profile.missing_pct:.2f}%</td>"
            f"<td class='num'>{profile.memory_mb:.1f}</td></tr>"
        )

        dtype_rows = "".join(
            f"<tr><td>{column}</td><td>{dtype}</td><td class='num'>{profile.cardinality[column]:,}</td>"
            f"<td class='num'>{profile.missing[column]:,}</td></tr>"
            for column, dtype in profile.dtypes.items()
        )

        numeric = frame.select_dtypes(include=[np.number])
        describe_html = "<p class='muted'>No numeric columns.</p>"
        if not numeric.empty:
            describe_html = numeric.describe().T.round(3).to_html(classes="grid", border=0)

        categorical_blocks = []
        for column in frame.select_dtypes(include=["object", "string", "category"]).columns[:6]:
            counts = frame[column].value_counts(dropna=False).head(6)
            items = "".join(f"<li>{str(index)} <span class='muted'>({value:,})</span></li>" for index, value in counts.items())
            categorical_blocks.append(f"<div class='cat'><h4>{column}</h4><ul>{items}</ul></div>")
        categorical_html = "".join(categorical_blocks) or "<p class='muted'>No categorical columns.</p>"

        sections.append(
            f"""
<section>
  <h2>{name}</h2>
  <div class="cards">
    <div class="card"><div class="k">Rows</div><div class="v">{profile.rows:,}</div></div>
    <div class="card"><div class="k">Columns</div><div class="v">{profile.columns}</div></div>
    <div class="card"><div class="k">Missing</div><div class="v">{profile.missing_pct:.2f}%</div></div>
    <div class="card"><div class="k">Duplicates</div><div class="v">{profile.duplicate_rows:,}</div></div>
  </div>
  <div class="split">
    <figure><img src="data:image/png;base64,{plot_missingness(frame)}" alt="missingness"><figcaption>Missing values</figcaption></figure>
    <figure><img src="data:image/png;base64,{plot_correlation(frame)}" alt="correlation"><figcaption>Correlation</figcaption></figure>
  </div>
  <h3>Schema</h3>
  <table class="grid"><thead><tr><th>Column</th><th>dtype</th><th>Unique</th><th>Missing</th></tr></thead>
  <tbody>{dtype_rows}</tbody></table>
  <h3>Numeric summary</h3>
  {describe_html}
  <h3>Top categories</h3>
  <div class="cats">{categorical_html}</div>
</section>
"""
        )

    target_html = ""
    first_frame = next(iter(tables.values()))
    if target and target in first_frame.columns:
        candidates = [
            column
            for column in first_frame.columns
            if column != target
            and (first_frame[column].dtype == object or str(first_frame[column].dtype) in {"string", "category"})
            and first_frame[column].nunique(dropna=True) <= 25
        ]
        group_column = (
            "acquisition_channel"
            if "acquisition_channel" in candidates
            else (candidates[0] if candidates else None)
        )
        group_figure = ""
        if group_column:
            label = group_column.replace("_", " ")
            group_figure = (
                f'<figure><img src="data:image/png;base64,{plot_churn_by(first_frame, group_column, target)}" '
                f'alt="churn by group"><figcaption>Churn by {label}</figcaption></figure>'
            )
        target_html = f"""
<section>
  <h2>Target: {target}</h2>
  <div class="split">
    <figure><img src="data:image/png;base64,{plot_target_balance(first_frame, target)}" alt="target"><figcaption>Class balance</figcaption></figure>
    {group_figure}
  </div>
</section>
"""

    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>{title}</title>
<style>
  body {{ font-family:-apple-system,Segoe UI,Roboto,Arial,sans-serif; margin:0; background:#f5f7fa; color:#1b2430; }}
  header {{ background:{NAVY}; color:#fff; padding:28px 36px; }}
  header h1 {{ margin:0 0 6px; font-size:24px; }}
  header p {{ margin:0; opacity:.8; font-size:13px; }}
  .wrap {{ padding:24px 36px 60px; max-width:1400px; }}
  section {{ background:#fff; border-radius:12px; padding:22px 26px; margin-bottom:22px;
             box-shadow:0 1px 3px rgba(16,24,40,.08); }}
  h2 {{ margin-top:0; color:{NAVY}; border-bottom:2px solid #eef2f7; padding-bottom:8px; }}
  h3 {{ color:#344054; margin-top:26px; }}
  h4 {{ margin:0 0 6px; font-size:13px; color:#475467; }}
  .cards {{ display:flex; gap:14px; flex-wrap:wrap; margin:14px 0 20px; }}
  .card {{ background:#f8fafc; border-radius:9px; padding:12px 18px; min-width:120px; }}
  .card .k {{ font-size:11px; text-transform:uppercase; letter-spacing:.06em; color:#667085; }}
  .card .v {{ font-size:22px; font-weight:700; }}
  .split {{ display:grid; grid-template-columns:1fr 1fr; gap:20px; align-items:start; }}
  figure {{ margin:0; }}
  img {{ max-width:100%; border-radius:8px; border:1px solid #eef2f7; }}
  figcaption {{ font-size:12px; color:#667085; margin-top:6px; }}
  table.grid {{ width:100%; border-collapse:collapse; font-size:12.5px; }}
  table.grid th {{ background:#eef2f7; text-align:left; padding:7px 9px; color:#475467; }}
  table.grid td {{ padding:6px 9px; border-top:1px solid #f1f4f8; }}
  td.num {{ text-align:right; font-variant-numeric:tabular-nums; }}
  .muted {{ color:#8a94a6; }}
  .cats {{ display:grid; grid-template-columns:repeat(3,1fr); gap:16px; }}
  .cat ul {{ margin:0; padding-left:16px; font-size:12.5px; }}
  @media (max-width:900px) {{ .split, .cats {{ grid-template-columns:1fr; }} }}
</style></head>
<body>
<header><h1>{title}</h1><p>NovaCart synthetic dataset &middot; generated {datetime.now():%Y-%m-%d %H:%M}</p></header>
<div class="wrap">
<section>
  <h2>Dataset overview</h2>
  <table class="grid"><thead><tr><th>Table</th><th>Rows</th><th>Columns</th><th>Duplicates</th><th>Missing</th><th>Memory (MB)</th></tr></thead>
  <tbody>{''.join(overview_rows)}</tbody></table>
</section>
{target_html}
{''.join(sections)}
</div></body></html>"""
    output_path.write_text(document, encoding="utf-8")
    LOGGER.info("automated EDA profile written to %s", output_path)
    return output_path


def correlation_with_target(
    frame: pd.DataFrame, target: str = "churned", top: int = 15
) -> pd.DataFrame:
    """Numeric features ranked by Spearman correlation with the target."""
    numeric = frame.select_dtypes(include=[np.number])
    if target not in numeric:
        return pd.DataFrame(columns=["feature", "correlation"])
    correlations = numeric.corr(method="spearman")[target].drop(labels=[target], errors="ignore")
    out = correlations.abs().sort_values(ascending=False).head(top).index
    result = pd.DataFrame({"feature": out, "correlation": correlations.loc[out].values})
    result["abs_correlation"] = result["correlation"].abs().round(4)
    return result.reset_index(drop=True)
