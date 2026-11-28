"""Unit tests for the automated EDA profile (Unit 2, Sessions 13-18)."""

from __future__ import annotations

import pandas as pd

from novacart.eda import (
    automated_profile,
    correlation_with_target,
    plot_churn_by,
    plot_missingness,
    plot_target_balance,
)


def test_plot_helpers_return_base64_images():
    frame = pd.DataFrame(
        {
            "a": [1.0, None, 3.0, 4.0],
            "b": [1, 2, 3, 4],
            "churned": [0, 1, 0, 1],
            "channel": ["Email", "Social", "Email", "Social"],
        }
    )
    for image in (
        plot_missingness(frame),
        plot_target_balance(frame),
        plot_churn_by(frame, "channel"),
    ):
        assert isinstance(image, str)
        assert len(image) > 500


def test_automated_profile_writes_a_self_contained_html(tmp_path):
    frame = pd.DataFrame(
        {
            "customer_id": ["C1", "C2", "C3"],
            "amount": [10.0, 20.0, None],
            "channel": ["Email", "Social", "Email"],
            "churned": [0, 1, 0],
        }
    )
    output = automated_profile(
        {"customers": frame}, tmp_path / "profile.html", title="Test profile", target="churned"
    )
    document = output.read_text(encoding="utf-8")

    assert "Test profile" in document
    assert "customers" in document
    assert "data:image/png;base64," in document
    assert document.startswith("<!doctype html>")
    assert "acquisition_channel" not in document  # optional target chart skipped


def test_correlation_with_target_ranks_features():
    frame = pd.DataFrame(
        {
            "churned": [0, 1, 0, 1, 0, 1],
            "strong": [0.0, 1.0, 0.1, 0.9, 0.2, 1.0],
            "noise": [1, 1, 2, 2, 1, 1],
        }
    )
    table = correlation_with_target(frame, "churned", top=2)
    assert table.iloc[0]["feature"] == "strong"
    assert table.iloc[0]["correlation"] > 0
    assert {"feature", "correlation", "abs_correlation"} == set(table.columns)
