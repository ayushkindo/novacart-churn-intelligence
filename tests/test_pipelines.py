"""Unit tests for the preprocessing and model pipelines (Units 3 and 4)."""

from __future__ import annotations

import numpy as np
import pytest

from novacart.features.build import ALL_FEATURES
from novacart.pipelines import (
    MODEL_NAMES,
    build_model_pipeline,
    build_preprocessor,
    describe_pipeline,
    make_model,
)


def test_preprocessor_transforms_every_feature_group(feature_frame):
    preprocessor = build_preprocessor()
    matrix = preprocessor.fit_transform(feature_frame[ALL_FEATURES])
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()

    assert matrix.shape[0] == len(feature_frame)
    assert matrix.shape[1] > len(ALL_FEATURES)  # one-hot + TF-IDF expand the columns
    assert np.isfinite(matrix).all()
    names = list(preprocessor.get_feature_names_out())
    assert len(names) == matrix.shape[1]


def test_pipeline_fits_and_predicts(feature_frame):
    pipeline = build_model_pipeline("logistic_regression", use_smote=False)
    pipeline.fit(feature_frame[ALL_FEATURES], feature_frame["churned"])
    probabilities = pipeline.predict_proba(feature_frame[ALL_FEATURES])[:, 1]

    assert len(probabilities) == len(feature_frame)
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
    assert pipeline.predict(feature_frame[ALL_FEATURES]).shape == (len(feature_frame),)


def test_describe_pipeline_lists_each_component(feature_frame):
    pipeline = build_model_pipeline("random_forest", use_smote=False)
    rows = describe_pipeline(pipeline)
    stages = {row["stage"] for row in rows}
    assert {"prep", "model"} <= stages
    components = {row["component"] for row in rows}
    assert {"num", "skew", "bin", "cat", "text"} <= components


def test_all_model_names_are_constructible():
    for name in MODEL_NAMES:
        assert make_model(name) is not None


def test_unknown_model_is_rejected():
    with pytest.raises(ValueError):
        make_model("magic_forest")
