"""Unit tests for the artifact registry and scoring helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd

from novacart.registry import RISK_BANDS, risk_band, score_customers


class _DummyModel:
    """Deterministic stand-in for a fitted pipeline."""

    def predict_proba(self, frame):
        probabilities = np.linspace(0.05, 0.95, len(frame))
        return np.column_stack([1 - probabilities, probabilities])


def test_risk_band_boundaries():
    assert risk_band(0.0) == "Low"
    assert risk_band(0.19) == "Low"
    assert risk_band(0.20) == "Medium"
    assert risk_band(0.44) == "Medium"
    assert risk_band(0.45) == "High"
    assert risk_band(1.0) == "High"
    assert [band[2] for band in RISK_BANDS] == ["Low", "Medium", "High"]


def test_score_customers_adds_bands_and_revenue_at_risk():
    frame = pd.DataFrame(
        {
            "customer_id": [f"C{i}" for i in range(10)],
            "revenue_90d": np.arange(10) * 100.0,
        }
    )
    scored = score_customers(_DummyModel(), frame, threshold=0.5)

    assert len(scored) == 10
    assert scored["churn_probability"].is_monotonic_decreasing
    assert set(scored["risk_band"]) <= {"Low", "Medium", "High"}
    assert {"revenue_at_risk", "churn_prediction"} <= set(scored.columns)
    assert (scored["revenue_at_risk"] >= 0).all()
    assert scored["churn_probability"].between(0, 1).all()


def test_score_customers_respects_the_threshold():
    frame = pd.DataFrame({"customer_id": ["A", "B"], "revenue_90d": [10.0, 20.0]})
    scored = score_customers(_DummyModel(), frame, threshold=0.99)
    assert (scored["churn_prediction"] == 0).all()
