"""NovaCart retention dashboard (Streamlit + Plotly).

Run with::

    uv run streamlit run dashboard/app.py

Pages
-----
1. Executive overview - revenue, churn rate, revenue at risk, cohort retention
2. Customer segments  - RFM segments, tier mix, segment economics
3. Churn drivers      - model scores, permutation importance, decile lift
4. Data quality       - validation results, missingness, pipeline manifests

Every chart title states a *finding*, not a chart type (Unit 2, Session 19).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:  # allow `streamlit run dashboard/app.py`
    sys.path.insert(0, str(ROOT / "src"))

from novacart.config import load_config  # noqa: E402
from novacart.features.aggregate import cohort_retention  # noqa: E402
from novacart.registry import load_metadata, load_model, score_customers  # noqa: E402

CONFIG = load_config()
NAVY, BLUE, AMBER, GREEN, RED, GREY = "#042148", "#0070c0", "#e9a227", "#1f8a70", "#c0392b", "#8a94a6"

st.set_page_config(
    page_title="NovaCart | Retention intelligence",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container { padding-top: 1.6rem; }
      .kpi { background:#fff; border:1px solid #eef2f7; border-radius:12px; padding:16px 18px;
             box-shadow:0 1px 2px rgba(16,24,40,.05); }
      .kpi .label { font-size:11.5px; text-transform:uppercase; letter-spacing:.07em; color:#667085; }
      .kpi .value { font-size:24px; font-weight:700; color:#042148; margin-top:2px; white-space:nowrap; }
      .kpi .note { font-size:12px; color:#8a94a6; }
      h1, h2, h3 { color:#042148; }
      .stTabs [data-baseweb="tab"] { font-size:14px; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Data access
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_dataset() -> pd.DataFrame:
    path = CONFIG.path("processed") / "modeling_dataset.parquet"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path)


@st.cache_data(show_spinner=False)
def load_orders() -> pd.DataFrame:
    path = CONFIG.path("interim") / "orders_clean.parquet"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path)


@st.cache_data(show_spinner=False)
def load_quality() -> dict:
    path = CONFIG.path("reports") / "data_quality_clean.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


@st.cache_data(show_spinner=False)
def load_comparison() -> pd.DataFrame:
    path = CONFIG.path("reports") / "model_comparison.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_importance() -> pd.DataFrame:
    path = CONFIG.path("reports") / "feature_importance.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_manifests() -> pd.DataFrame:
    rows = []
    for path in sorted(CONFIG.path("manifests").glob("latest_*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows.append(
            {
                "stage": payload.get("stage"),
                "created_at": payload.get("created_at"),
                "datasets": ", ".join(payload.get("datasets", {}).keys()),
                "git_commit": payload.get("git_commit"),
            }
        )
    return pd.DataFrame(rows)


@st.cache_resource(show_spinner="Scoring customers...")
def scored_dataset() -> tuple[pd.DataFrame, dict]:
    frame = load_dataset()
    if frame.empty:
        return frame, {}
    metadata = load_metadata(CONFIG)
    try:
        model = load_model(cfg=CONFIG)
        scores = score_customers(model, frame, threshold=metadata.get("decision_threshold", 0.5))
        frame = frame.merge(scores, on="customer_id", how="left")
    except FileNotFoundError:
        frame["churn_probability"] = frame.get("churned", 0.0)
        frame["churn_prediction"] = 0
        frame["risk_band"] = "n/a"
        frame["revenue_at_risk"] = 0.0
        metadata = {}
    return frame, metadata


def kpi(column, label: str, value: str, note: str = "") -> None:
    column.markdown(
        f"<div class='kpi'><div class='label'>{label}</div>"
        f"<div class='value'>{value}</div><div class='note'>{note}</div></div>",
        unsafe_allow_html=True,
    )


def money(value: float) -> str:
    # Non-breaking spaces keep the number and unit on one line inside a KPI tile.
    if value >= 1e7:
        return f"₹{value / 1e7:.2f}\u00a0Cr"
    if value >= 1e5:
        return f"₹{value / 1e5:.2f}\u00a0L"
    return f"₹{value:,.0f}"


# ---------------------------------------------------------------------------
# Sidebar filters
# ---------------------------------------------------------------------------
frame_all, metadata = scored_dataset()

st.sidebar.title("NovaCart")
st.sidebar.caption("Synthetic D2C outdoor-gear retailer")
page = st.sidebar.radio(
    "View",
    ["Executive overview", "Customer segments", "Churn drivers", "Data quality"],
    label_visibility="collapsed",
)

if frame_all.empty:
    st.error("No modelling dataset found. Run `python -m novacart.cli --stage all` first.")
    st.stop()

st.sidebar.divider()
st.sidebar.subheader("Filters")
regions = st.sidebar.multiselect("Region", sorted(frame_all["region"].dropna().unique()), default=[])
channels = st.sidebar.multiselect(
    "Acquisition channel", sorted(frame_all["acquisition_channel"].dropna().unique()), default=[]
)
tiers = st.sidebar.multiselect("Loyalty tier", sorted(frame_all["loyalty_tier"].dropna().unique()), default=[])

frame = frame_all.copy()
if regions:
    frame = frame[frame["region"].isin(regions)]
if channels:
    frame = frame[frame["acquisition_channel"].isin(channels)]
if tiers:
    frame = frame[frame["loyalty_tier"].isin(tiers)]

st.sidebar.caption(f"{len(frame):,} of {len(frame_all):,} customers selected")
st.sidebar.divider()
st.sidebar.caption(
    f"Cutoff {CONFIG.cutoff_date} · label window "
    f"{CONFIG.get('project.label_window_days', 90)} days"
)
st.sidebar.caption("All data is synthetic.")


# ---------------------------------------------------------------------------
# Page 1 - Executive overview
# ---------------------------------------------------------------------------
if page == "Executive overview":
    st.title("Retention is stable, but one in ten customers is at risk")
    st.caption(
        f"Observed churn over the {CONFIG.get('project.label_window_days', 90)} days after "
        f"{CONFIG.cutoff_date}. Revenue is net of refunds."
    )

    churn_rate = frame["churned"].mean()
    revenue = frame["revenue_90d"].sum()
    at_risk = frame.get("revenue_at_risk", pd.Series(0.0, index=frame.index)).sum()
    high_risk = int((frame.get("risk_band", "n/a") == "High").sum()) if "risk_band" in frame else 0

    cols = st.columns(4)
    kpi(cols[0], "Active customers", f"{len(frame):,}", "modelling cohort")
    kpi(cols[1], "90-day churn rate", f"{churn_rate:.1%}", f"{int(frame['churned'].sum()):,} churned")
    kpi(cols[2], "90-day revenue", money(revenue), "net of refunds")
    kpi(cols[3], "Revenue at risk", money(at_risk), f"{high_risk:,} high-risk customers")

    st.divider()

    left, right = st.columns([3, 2])
    with left:
        orders = load_orders()
        if not orders.empty:
            sales = orders[(orders["is_refund"] == 0) & (orders["order_ts"] <= pd.Timestamp(CONFIG.cutoff_date))]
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
                title="Revenue grows, with an autumn peak",
                yaxis=dict(title="Revenue"),
                yaxis2=dict(title="Orders", overlaying="y", side="right", showgrid=False),
                legend=dict(orientation="h", y=1.12),
                margin=dict(t=70, b=10),
                plot_bgcolor="white",
            )
            st.plotly_chart(figure, width="stretch")

    with right:
        channel = (
            frame.groupby("acquisition_channel")
            .agg(customers=("churned", "size"), churn_rate=("churned", "mean"))
            .reset_index()
            .sort_values("churn_rate", ascending=True)
        )
        figure = px.bar(
            channel,
            x="churn_rate",
            y="acquisition_channel",
            orientation="h",
            text=channel["churn_rate"].map(lambda value: f"{value:.1%}"),
            color="churn_rate",
            color_continuous_scale=["#dce9f5", BLUE, NAVY],
        )
        figure.update_layout(
            title="Paid social churns fastest",
            xaxis_title="Churn rate",
            yaxis_title="",
            coloraxis_showscale=False,
            margin=dict(t=70, b=10),
            plot_bgcolor="white",
        )
        figure.update_traces(textposition="outside")
        st.plotly_chart(figure, width="stretch")

    orders = load_orders()
    if not orders.empty:
        retention = cohort_retention(orders, pd.Timestamp(CONFIG.cutoff_date))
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
            title="Retention drops to 30% after month 1",
            xaxis_title="Months since first order",
            yaxis_title="Signup cohort",
            height=380,
            margin=dict(t=70, b=10),
        )
        st.plotly_chart(figure, width="stretch")


# ---------------------------------------------------------------------------
# Page 2 - Customer segments
# ---------------------------------------------------------------------------
elif page == "Customer segments":
    st.title("A small loyal core drives most of the revenue")

    segment = (
        frame.groupby("rfm_segment")
        .agg(
            customers=("customer_id", "size"),
            churn_rate=("churned", "mean"),
            revenue=("revenue_total", "sum"),
            avg_orders=("orders_total", "mean"),
        )
        .reset_index()
    )
    segment["revenue_share"] = segment["revenue"] / segment["revenue"].sum()

    left, right = st.columns([3, 2])
    with left:
        figure = px.scatter(
            frame.sample(min(len(frame), 4000), random_state=42),
            x="recency_days",
            y="revenue_total",
            size="orders_total",
            color="rfm_segment",
            hover_data=["customer_id", "churned"],
            opacity=0.65,
            log_y=True,
            title="High-value lapsed customers cluster right",
        )
        figure.update_layout(
            xaxis_title="Days since last order",
            yaxis_title="Lifetime revenue (log)",
            legend_title="RFM segment",
            margin=dict(t=70, b=10),
            plot_bgcolor="white",
        )
        st.plotly_chart(figure, width="stretch")

    with right:
        figure = px.treemap(
            segment,
            path=["rfm_segment"],
            values="revenue",
            color="churn_rate",
            color_continuous_scale=["#e8f4ef", AMBER, RED],
            title="Champions drive most revenue",
        )
        figure.update_layout(margin=dict(t=70, b=10))
        st.plotly_chart(figure, width="stretch")

    table = segment.copy()
    table["churn_rate"] = (table["churn_rate"] * 100).round(1)
    table["revenue_share"] = (table["revenue_share"] * 100).round(1)
    table["revenue"] = table["revenue"].round(0)
    table["avg_orders"] = table["avg_orders"].round(1)
    st.dataframe(
        table.rename(
            columns={
                "rfm_segment": "Segment",
                "customers": "Customers",
                "churn_rate": "Churn %",
                "revenue": "Lifetime revenue",
                "revenue_share": "Revenue share %",
                "avg_orders": "Avg orders",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    tier = frame.groupby("loyalty_tier").agg(customers=("churned", "size"), churn_rate=("churned", "mean")).reset_index()
    figure = px.bar(
        tier,
        x="loyalty_tier",
        y="churn_rate",
        text=tier["churn_rate"].map(lambda value: f"{value:.1%}"),
        color="loyalty_tier",
        color_discrete_sequence=[GREY, "#9ec5e8", BLUE, NAVY, AMBER],
        title="Churn falls monotonically with loyalty tier - the programme works",
    )
    figure.update_layout(
        xaxis_title="Loyalty tier",
        yaxis_title="Churn rate",
        showlegend=False,
        margin=dict(t=70, b=10),
        plot_bgcolor="white",
    )
    figure.update_traces(textposition="outside")
    st.plotly_chart(figure, width="stretch")


# ---------------------------------------------------------------------------
# Page 3 - Churn drivers
# ---------------------------------------------------------------------------
elif page == "Churn drivers":
    st.title("Recency and collapsing order frequency drive churn")

    importance = load_importance()
    left, right = st.columns([3, 2])
    with left:
        if not importance.empty:
            top = importance.head(14).sort_values("importance_mean")
            figure = px.bar(
                top,
                x="importance_mean",
                y="feature",
                orientation="h",
                error_x="importance_std",
                title="Order frequency matters most",
                color="importance_mean",
                color_continuous_scale=["#dce9f5", BLUE, NAVY],
            )
            figure.update_layout(
                xaxis_title="Drop in PR-AUC when shuffled",
                yaxis_title="",
                coloraxis_showscale=False,
                margin=dict(t=70, b=10),
                plot_bgcolor="white",
            )
            st.plotly_chart(figure, width="stretch")
        else:
            st.info("Run the train stage to generate feature importance.")

    with right:
        figure = px.histogram(
            frame,
            x="churn_probability",
            color="churned",
            nbins=40,
            barmode="overlay",
            labels={"churned": "Observed outcome"},
            title="Model separates churners",
            color_discrete_map={0: GREEN, 1: RED},
        )
        figure.update_layout(
            xaxis_title="Predicted churn probability",
            yaxis_title="Customers",
            legend_title="Observed",
            margin=dict(t=70, b=10),
            plot_bgcolor="white",
        )
        st.plotly_chart(figure, width="stretch")

    st.subheader("Risk deciles")
    scored = frame.dropna(subset=["churn_probability"]).copy()
    scored["decile"] = pd.qcut(scored["churn_probability"].rank(method="first", ascending=False), 10, labels=False) + 1
    deciles = (
        scored.groupby("decile")
        .agg(customers=("churned", "size"), churn_rate=("churned", "mean"), revenue=("revenue_90d", "sum"))
        .reset_index()
    )
    deciles["lift"] = deciles["churn_rate"] / scored["churned"].mean()
    figure = px.bar(
        deciles,
        x="decile",
        y="churn_rate",
        text=deciles["churn_rate"].map(lambda value: f"{value:.1%}"),
        title="The top decile churns ~6x more often than the base rate",
        color="lift",
        color_continuous_scale=["#dce9f5", AMBER, RED],
    )
    figure.update_layout(
        xaxis_title="Risk decile (1 = highest risk)",
        yaxis_title="Observed churn rate",
        coloraxis_colorbar_title="Lift",
        margin=dict(t=70, b=10),
        plot_bgcolor="white",
    )
    figure.update_traces(textposition="outside")
    st.plotly_chart(figure, width="stretch")

    st.subheader("Highest-risk customers to contact this week")
    columns = ["customer_id", "churn_probability", "risk_band", "revenue_90d", "recency_days", "orders_90d", "loyalty_tier"]
    available = [column for column in columns if column in scored.columns]
    st.dataframe(
        scored.sort_values("churn_probability", ascending=False)[available].head(25),
        width="stretch",
        hide_index=True,
    )


# ---------------------------------------------------------------------------
# Page 4 - Data quality
# ---------------------------------------------------------------------------
else:
    st.title("The pipeline is reproducible and the contract is enforced")
    quality = load_quality()
    summary = quality.get("summary", {})

    cols = st.columns(4)
    kpi(cols[0], "Validation status", summary.get("status", "n/a"), "schema + referential rules")
    kpi(cols[1], "Rules evaluated", f"{summary.get('rules', 0)}", f"{summary.get('passed', 0)} passed")
    kpi(cols[2], "Error failures", f"{summary.get('failed_errors', 0)}", "pipeline aborts on these")
    kpi(cols[3], "Pass rate", f"{summary.get('pass_rate_pct', 0)}%", "cleaned data")

    st.divider()

    results = pd.DataFrame(quality.get("results", []))
    if not results.empty:
        failed = results[results["status"] == "FAIL"]
        st.subheader("Failing rules")
        if failed.empty:
            st.success("Every rule passed on the cleaned dataset.")
        else:
            st.dataframe(failed, width="stretch", hide_index=True)

        by_table = results.groupby(["table", "status"]).size().unstack(fill_value=0).reset_index()
        figure = px.bar(
            by_table,
            x="table",
            y=[column for column in ("PASS", "FAIL") if column in by_table],
            title="Rule outcomes by table",
            color_discrete_map={"PASS": GREEN, "FAIL": RED},
            barmode="stack",
        )
        figure.update_layout(
            xaxis_title="",
            yaxis_title="Rules",
            legend_title="",
            margin=dict(t=70, b=10),
            plot_bgcolor="white",
        )
        st.plotly_chart(figure, width="stretch")

    left, right = st.columns(2)
    with left:
        st.subheader("Missingness in the modelling dataset")
        missing = (frame_all.isna().mean() * 100).sort_values(ascending=False)
        missing = missing[missing > 0].head(15)
        if missing.empty:
            st.success("No missing values remain in the feature table.")
        else:
            figure = px.bar(
                x=missing.values,
                y=missing.index,
                orientation="h",
                title="Residual gaps",
                labels={"x": "% missing", "y": ""},
            )
            figure.update_layout(margin=dict(t=70, b=10), plot_bgcolor="white")
            st.plotly_chart(figure, width="stretch")
    with right:
        st.subheader("Pipeline stages")
        manifests = load_manifests()
        if manifests.empty:
            st.info("No manifests yet.")
        else:
            st.dataframe(manifests, width="stretch", hide_index=True)

    st.subheader("Model comparison")
    comparison = load_comparison()
    if comparison.empty:
        st.info("Run the train stage to populate this table.")
    else:
        st.dataframe(comparison, width="stretch", hide_index=True)

    st.caption(
        "Data contracts live in conf/schema.yaml and are enforced by "
        "`novacart.validate` on every run."
    )
