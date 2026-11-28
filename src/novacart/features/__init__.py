"""Reusable feature-engineering modules (Unit 3)."""

from __future__ import annotations

from .aggregate import window_features
from .build import (
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    SKEWED_FEATURES,
    TEXT_FEATURE,
    build_modeling_dataset,
    compute_labels,
    feature_dictionary,
)
from .datetime_features import add_calendar_features
from .rfm import add_rfm_features, rfm_segment
from .text_features import build_customer_documents, top_terms

__all__ = [
    "BINARY_FEATURES",
    "CATEGORICAL_FEATURES",
    "NUMERIC_FEATURES",
    "SKEWED_FEATURES",
    "TEXT_FEATURE",
    "add_calendar_features",
    "add_rfm_features",
    "build_customer_documents",
    "build_modeling_dataset",
    "compute_labels",
    "feature_dictionary",
    "rfm_segment",
    "top_terms",
    "window_features",
]
