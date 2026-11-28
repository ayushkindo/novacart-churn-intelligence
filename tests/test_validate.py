"""Unit tests for the validation engine (Unit 1, Sessions 7 and 10)."""

from __future__ import annotations

import json

import pandas as pd

from novacart.validate import (
    ValidationReport,
    check_date_bounds,
    check_referential_integrity,
    run_validation,
    validate_table,
)

SPEC = {
    "columns": {
        "id": {"required": True, "unique": True, "dtype": "string"},
        "amount": {"required": True, "min": 0, "max": 100, "severity": "error"},
        "channel": {"allowed": ["Email", "Social"], "severity": "warning"},
    },
    "rules": [
        {
            "name": "amount_positive",
            "expr": "amount > 0",
            "description": "Amount must be positive.",
            "severity": "error",
        }
    ],
}


def test_validate_table_records_passes_and_failures():
    frame = pd.DataFrame(
        {
            "id": ["A", "A", "C"],
            "amount": [10.0, None, 150.0],
            "channel": ["Email", "Postal", "Social"],
        }
    )
    results = validate_table(frame, SPEC, "demo")
    by_rule = {result.rule: result for result in results}

    assert by_rule["unique::id"].failures == 1
    assert by_rule["required::amount"].failures == 1
    assert by_rule["range::amount"].failures == 1  # 150 > 100
    assert by_rule["allowed::channel"].failures == 1
    assert by_rule["amount_positive"].failures == 1  # the null amount fails too
    assert by_rule["required::id"].passed
    assert by_rule["dtype::id"].passed


def test_validate_table_flags_a_missing_column():
    frame = pd.DataFrame({"id": ["A"]})
    results = validate_table(frame, SPEC, "demo")
    missing = [r for r in results if r.rule == "column_present::amount"]
    assert len(missing) == 1
    assert missing[0].severity == "error"
    assert missing[0].failures == 1


def test_report_summary_and_renderers(tmp_path):
    frame = pd.DataFrame({"id": ["A", "B"], "amount": [10.0, 20.0], "channel": ["Email", "Social"]})
    report = ValidationReport()
    report.extend(validate_table(frame, SPEC, "demo"))

    summary = report.summary()
    assert summary["status"] == "PASS"
    assert summary["failed_errors"] == 0
    assert summary["pass_rate_pct"] == 100.0

    json_path = report.to_json(tmp_path / "report.json")
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["summary"]["rules"] == len(report.results)

    html_path = report.to_html(tmp_path / "report.html", "Quality")
    assert "Quality" in html_path.read_text(encoding="utf-8")

    failing = ValidationReport()
    failing.extend(validate_table(frame.assign(amount=[-1.0, 2.0]), SPEC, "demo"))
    assert failing.summary()["status"] == "FAIL"
    assert not failing.failures().empty


def test_run_validation_reads_the_yaml_contract(tmp_path):
    schema = tmp_path / "schema.yaml"
    schema.write_text(
        """
tables:
  demo:
    columns:
      id: {required: true, unique: true, dtype: string}
      amount: {required: true, min: 0}
""",
        encoding="utf-8",
    )
    frame = pd.DataFrame({"id": ["A", "B"], "amount": [1.0, 2.0]})
    report = run_validation({"demo": frame}, schema)
    assert report.passed
    # id: required + unique + dtype; amount: required + range
    assert len(report.results) == 5


def test_referential_integrity_detects_orphans():
    child = pd.DataFrame({"customer_id": ["C1", "C9"]})
    parent = pd.DataFrame({"customer_id": ["C1", "C2"]})
    result = check_referential_integrity(child, parent, "customer_id", "customer_id", "orders", "customers")
    assert result.failures == 1
    assert result.severity == "error"
    assert "fk::" in result.rule


def test_date_bounds_are_reported_as_warnings():
    frame = pd.DataFrame({"ts": pd.to_datetime(["2024-01-01", "2030-01-01"])})
    result = check_date_bounds(frame, "ts", pd.Timestamp("2023-01-01"), pd.Timestamp("2026-01-01"), "demo")
    assert result.failures == 1
    assert result.severity == "warning"
