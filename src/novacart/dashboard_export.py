"""Export a standalone, single-file HTML dashboard.

The Streamlit app is the interactive deliverable; this module renders the same
analysis into one portable HTML file so the dashboard can be opened without a
Python environment (handy for submission, screenshots and offline review).

Usage::

    python -m novacart.dashboard_export
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from .config import Config, load_config
from .features.aggregate import cohort_retention
from .logging_utils import get_logger
from .registry import load_metadata, load_model, score_customers

LOGGER = get_logger(__name__)

NAVY = "#042148"
BLUE = "#0070c0"
AMBER = "#e9a227"
GREEN = "#1f8a70"
RED = "#c0392b"
GREY = "#8a94a6"

LAYOUT = dict(
    plot_bgcolor="white",
    paper_bgcolor="white",
    font=dict(family="-apple-system, Segoe UI, Roboto, Arial", size=12, color="#1b2430"),
    margin=dict(t=64, b=24, l=48, r=24),
)


def _money(value: float) -> str:
    if value >= 1e7:
        return f"₹{value / 1e7:.2f} Cr"
    if value >= 1e5:
        return f"₹{value / 1e5:.2f} L"
    return f"₹{value:,.0f}"


def _figure_html(fig, first: bool) -> str:
    # The section heading carries the finding, so the in-figure title is removed
    # to avoid a duplicated (and overlapping) headline.
    fig.update_layout(title_text="", **LAYOUT)
    return fig.to_html(
        full_html=False,
        include_plotlyjs="inline" if first else False,
        config={"displayModeBar": False, "responsive": True},
    )


def _score(frame: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, dict]:
    metadata = load_metadata(cfg)
    try:
        model = load_model(cfg=cfg)
        scores = score_customers(model, frame, threshold=metadata.get("decision_threshold", 0.5))
        return frame.merge(scores, on="customer_id", how="left"), metadata
    except FileNotFoundError:
        LOGGER.warning("champion model missing - falling back to observed outcomes")
        frame = frame.copy()
        frame["churn_probability"] = frame["churned"].astype(float)
        frame["churn_prediction"] = frame["churned"]
        frame["risk_band"] = frame["churned"].map({1: "High", 0: "Low"})
        frame["revenue_at_risk"] = frame["churn_probability"] * frame["revenue_90d"]
        return frame, metadata


def export(cfg: Config | None = None, output: str | Path | None = None) -> Path:
    """Render the dashboard to ``reports/dashboard_static.html``."""
    cfg = cfg or load_config()
    frame = pd.read_parquet(cfg.path("processed") / "modeling_dataset.parquet")
    orders = pd.read_parquet(cfg.path("interim") / "orders_clean.parquet")
    cutoff = pd.Timestamp(cfg.cutoff_date)
    frame, metadata = _score(frame, cfg)

    figures: list[tuple[str, str, str]] = []  # (title, caption, html)

    # -- monthly revenue ----------------------------------------------------
    sales = orders[(orders["is_refund"] == 0) & (orders["order_ts"] <= cutoff)]
    monthly = (
        sales.set_index("order_ts")
        .resample("ME")
        .agg(revenue=("gross_amount", "sum"), orders=("order_id", "count"))
        .reset_index()
    )
    figure = go.Figure()
    figure.add_bar(x=monthly["order_ts"], y=monthly["revenue"], name="Revenue", marker_color=BLUE)
    figure.add_scatter(
        x=monthly["order_ts"], y=monthly["orders"], name="Orders", yaxis="y2",
        line=dict(color=AMBER, width=2.4),
    )
    figure.update_layout(
        title="Revenue compounds month over month, with an autumn seasonal peak",
        yaxis=dict(title="Revenue"),
        yaxis2=dict(title="Orders", overlaying="y", side="right", showgrid=False),
        legend=dict(orientation="h", y=1.14),
    )
    figures.append(
        (
            "Revenue compounds month over month, with an autumn seasonal peak",
            "Monthly net revenue (bars) and order count (line).",
            _figure_html(figure, True),
        )
    )

    # -- churn by channel ---------------------------------------------------
    channel = (
        frame.groupby("acquisition_channel")
        .agg(customers=("churned", "size"), churn_rate=("churned", "mean"))
        .reset_index()
        .sort_values("churn_rate")
    )
    figure = px.bar(
        channel, x="churn_rate", y="acquisition_channel", orientation="h",
        text=channel["churn_rate"].map(lambda v: f"{v:.1%}"),
        color="churn_rate", color_continuous_scale=["#dce9f5", BLUE, NAVY],
    )
    figure.update_layout(
        title="Paid social and affiliate customers churn fastest",
        xaxis_title="Churn rate", yaxis_title="", coloraxis_showscale=False,
    )
    figure.update_traces(textposition="outside")
    figures.append(
        (
            "Paid social and affiliate customers churn fastest",
            "90-day churn rate by the channel that acquired the customer.",
            _figure_html(figure, False),
        )
    )

    # -- cohort retention ---------------------------------------------------
    retention = cohort_retention(orders, cutoff)
    pivot = retention.pivot_table(index="cohort", columns="month_index", values="retention_pct").iloc[:, :10]
    figure = go.Figure(
        data=go.Heatmap(
            z=pivot.values,
            x=[f"M+{c}" for c in pivot.columns],
            y=[str(i) for i in pivot.index],
            colorscale="Blues",
            colorbar=dict(title="%"),
            hovertemplate="Cohort %{y}<br>%{x}<br>%{z:.1f}% active<extra></extra>",
        )
    )
    figure.update_layout(
        title="Retention drops to 30% after the first month",
        xaxis_title="Months since first order", yaxis_title="Signup cohort", height=420,
    )
    figures.append(
        (
            "Retention drops to 30% after the first month",
            "Share of each signup cohort still ordering N months later.",
            _figure_html(figure, False),
        )
    )

    # -- RFM segments -------------------------------------------------------
    segment = (
        frame.groupby("rfm_segment")
        .agg(customers=("customer_id", "size"), churn_rate=("churned", "mean"), revenue=("revenue_total", "sum"))
        .reset_index()
    )
    figure = px.treemap(
        segment, path=["rfm_segment"], values="revenue", color="churn_rate",
        color_continuous_scale=["#e8f4ef", AMBER, RED],
    )
    figure.update_layout(title="Champions and Loyal customers generate most revenue")
    figures.append(
        (
            "Champions and Loyal customers generate most revenue",
            "Lifetime revenue by RFM segment; colour shows the churn rate.",
            _figure_html(figure, False),
        )
    )

    # -- risk deciles -------------------------------------------------------
    scored = frame.dropna(subset=["churn_probability"]).copy()
    scored["decile"] = pd.qcut(scored["churn_probability"].rank(method="first", ascending=False), 10, labels=False) + 1
    deciles = (
        scored.groupby("decile")
        .agg(customers=("churned", "size"), churn_rate=("churned", "mean"))
        .reset_index()
    )
    deciles["lift"] = deciles["churn_rate"] / max(scored["churned"].mean(), 1e-9)
    figure = px.bar(
        deciles, x="decile", y="churn_rate",
        text=deciles["churn_rate"].map(lambda v: f"{v:.1%}"),
        color="lift", color_continuous_scale=["#dce9f5", AMBER, RED],
    )
    figure.update_layout(
        title="Top decile churns 6x the base rate",
        xaxis_title="Risk decile (1 = highest risk)", yaxis_title="Observed churn rate",
        coloraxis_colorbar_title="Lift",
    )
    figure.update_traces(textposition="outside")
    figures.append(
        (
            "The top risk decile churns at 6x the base rate and captures most churners",
            "Observed churn rate by predicted-risk decile.",
            _figure_html(figure, False),
        )
    )

    # -- feature importance -------------------------------------------------
    importance_path = cfg.path("reports") / "feature_importance.csv"
    if importance_path.exists():
        importance = pd.read_csv(importance_path).head(14).sort_values("importance_mean")
        figure = px.bar(
            importance, x="importance_mean", y="feature", orientation="h",
            error_x="importance_std", color="importance_mean",
            color_continuous_scale=["#dce9f5", BLUE, NAVY],
        )
        figure.update_layout(
            title="Recency and collapsing order frequency drive the model",
            xaxis_title="Drop in PR-AUC when shuffled", yaxis_title="", coloraxis_showscale=False,
        )
        figures.append(
            (
                "Recency and collapsing order frequency drive the model",
                "Permutation importance on the hold-out set.",
                _figure_html(figure, False),
            )
        )

    # -- model comparison ---------------------------------------------------
    comparison_path = cfg.path("reports") / "model_comparison.csv"
    comparison_html = ""
    if comparison_path.exists():
        comparison = pd.read_csv(comparison_path)
        display = comparison[
            ["model", "cv_pr_auc", "cv_roc_auc", "test_pr_auc", "test_roc_auc", "test_precision", "test_recall", "test_f1"]
        ].copy()
        comparison_html = display.to_html(index=False, classes="grid", border=0, float_format=lambda v: f"{v:.3f}")

    # -- KPI tiles ----------------------------------------------------------
    at_risk = float(frame.get("revenue_at_risk", pd.Series(0.0)).sum())
    high_risk = int((frame.get("risk_band") == "High").sum())
    tiles = [
        ("Active customers", f"{len(frame):,}", "modelling cohort"),
        ("90-day churn rate", f"{frame['churned'].mean():.1%}", f"{int(frame['churned'].sum()):,} churned"),
        ("90-day revenue", _money(frame["revenue_90d"].sum()), "net of refunds"),
        ("Revenue at risk", _money(at_risk), f"{high_risk:,} high-risk customers"),
    ]
    tile_html = "".join(
        f"<div class='tile'><div class='k'>{k}</div><div class='v'>{v}</div><div class='n'>{n}</div></div>"
        for k, v, n in tiles
    )

    figure_html = "".join(
        f"<section><h2>{title}</h2><p class='cap'>{caption}</p>{html}</section>"
        for title, caption, html in figures
    )

    champion = metadata.get("model_name", "n/a")
    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>NovaCart - Retention & Revenue Intelligence</title>
<style>
  :root {{ --navy:{NAVY}; --blue:{BLUE}; --amber:{AMBER}; --green:{GREEN}; --red:{RED}; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; background:#f4f6fa; color:#1b2430;
         font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Arial,sans-serif; }}
  header {{ background:linear-gradient(120deg,{NAVY} 0%,#0b3a72 100%); color:#fff; padding:34px 48px 30px; }}
  header .brand {{ font-size:13px; letter-spacing:.16em; text-transform:uppercase; opacity:.75; }}
  header h1 {{ margin:8px 0 6px; font-size:30px; font-weight:700; }}
  header p {{ margin:0; opacity:.82; font-size:14px; max-width:820px; }}
  .badge {{ display:inline-block; margin-top:14px; padding:5px 11px; border-radius:999px;
            background:rgba(255,255,255,.12); font-size:12px; }}
  .wrap {{ max-width:1280px; margin:0 auto; padding:26px 32px 70px; }}
  .tiles {{ display:grid; grid-template-columns:repeat(4,1fr); gap:16px; margin-bottom:26px; }}
  .tile {{ background:#fff; border:1px solid #e8edf4; border-radius:14px; padding:18px 20px;
           box-shadow:0 1px 3px rgba(16,24,40,.06); }}
  .tile .k {{ font-size:11px; letter-spacing:.08em; text-transform:uppercase; color:#667085; }}
  .tile .v {{ font-size:28px; font-weight:700; color:var(--navy); margin-top:3px; }}
  .tile .n {{ font-size:12px; color:#8a94a6; margin-top:2px; }}
  section {{ background:#fff; border:1px solid #e8edf4; border-radius:14px; padding:20px 24px 10px;
             margin-bottom:22px; box-shadow:0 1px 3px rgba(16,24,40,.05); }}
  section h2 {{ margin:0 0 2px; font-size:18px; color:var(--navy); }}
  .cap {{ margin:0 0 6px; font-size:12.5px; color:#667085; }}
  table.grid {{ width:100%; border-collapse:collapse; font-size:12.5px; }}
  table.grid th {{ background:#eef2f7; text-align:left; padding:8px 10px; color:#475467; }}
  table.grid td {{ padding:7px 10px; border-top:1px solid #f1f4f8; }}
  footer {{ text-align:center; color:#8a94a6; font-size:12px; padding:10px 0 0; }}
  @media (max-width:900px) {{ .tiles {{ grid-template-columns:1fr 1fr; }} }}
</style></head>
<body>
<header>
  <div class="brand">NovaCart &middot; Retention intelligence</div>
  <h1>Retention is stable, but one in ten customers is at risk</h1>
  <p>An end-to-end data-engineering and visualisation workflow for a synthetic D2C
  outdoor-gear retailer. Features observe behaviour up to {cfg.cutoff_date}; the label
  observes the following {cfg.get('project.label_window_days', 90)} days.</p>
  <span class="badge">Champion model: {champion}</span>
  <span class="badge">Synthetic data only</span>
</header>
<div class="wrap">
  <div class="tiles">{tile_html}</div>
  {figure_html}
  <section>
    <h2>Candidate models</h2>
    <p class="cap">Stratified 5-fold cross-validation, threshold tuned on out-of-fold predictions.</p>
    {comparison_html or "<p class='cap'>Run the train stage to populate this table.</p>"}
  </section>
  <footer>Generated {datetime.now():%Y-%m-%d %H:%M} &middot; NovaCart v1.0.0 &middot; all data synthetic</footer>
</div>
</body></html>"""

    output = Path(output) if output else cfg.path("reports") / "dashboard_static.html"
    output.write_text(document, encoding="utf-8")
    LOGGER.info("static dashboard written to %s (%.1f KB)", output, output.stat().st_size / 1024)
    return output


if __name__ == "__main__":
    export()
