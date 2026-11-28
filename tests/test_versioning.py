"""Unit tests for data versioning and manifest diffing (Unit 1, Session 11)."""

from __future__ import annotations

import pandas as pd

from novacart.versioning import (
    build_manifest,
    describe_dataset,
    diff_manifests,
    frame_fingerprint,
    manifest_to_frame,
    sha256_file,
)


def test_frame_fingerprint_is_stable_and_content_sensitive():
    frame = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    same = frame.copy()
    changed = frame.copy()
    changed.loc[0, "a"] = 99

    assert frame_fingerprint(frame) == frame_fingerprint(same)
    assert frame_fingerprint(frame) != frame_fingerprint(changed)


def test_describe_dataset_for_frames_and_files(tmp_path):
    frame = pd.DataFrame({"a": [1, None], "b": ["x", "y"]})
    entry = describe_dataset("demo", frame)
    assert entry["rows"] == 2
    assert entry["columns"] == 2
    assert entry["missing_cells"] == 1
    assert entry["source"] == "in-memory"

    path = tmp_path / "demo.csv"
    frame.to_csv(path, index=False)
    file_entry = describe_dataset("demo_file", path)
    assert file_entry["bytes"] > 0
    assert file_entry["hash"] == sha256_file(path)
    assert file_entry["column_names"] == ["a", "b"]


def test_manifest_diff_reports_changes():
    before = build_manifest({"orders": pd.DataFrame({"a": [1]})}, "raw", {"seed": 42})
    after = build_manifest(
        {
            "orders": pd.DataFrame({"a": [1, 2]}),
            "customers": pd.DataFrame({"b": [1]}),
        },
        "raw",
    )
    diff = diff_manifests(before, after).set_index("dataset")

    assert diff.loc["orders", "change"] == "modified"
    assert diff.loc["customers", "change"] == "added"
    assert diff.loc["orders", "rows_after"] == 2


def test_manifest_table_is_readable():
    manifest = build_manifest({"orders": pd.DataFrame({"a": [1, 2]})}, "raw")
    table = manifest_to_frame(manifest)
    assert list(table.columns) == ["dataset", "rows", "columns", "bytes", "hash"]
    assert table.iloc[0]["rows"] == 2
