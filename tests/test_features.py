"""Tests for training-parity feature engineering."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
joblib = pytest.importorskip("joblib")

from src.excel_io import CANONICAL_HEADERS
from src.features import (
    BASE_FEATURES,
    LAGS,
    ROLLING_WINDOWS,
    build_model_input,
    make_features,
    prepare_model_input,
    transform_features,
)


ROOT = Path(__file__).parents[1]
DEPLOYMENT_DIR = ROOT / "artifacts" / "deployment"


def _raw_frame(rows: int = 48) -> pd.DataFrame:
    index = np.arange(rows, dtype=float)
    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01", periods=rows, freq="h"),
            "solar_power_raw": 100 + index,
            "wind_power_raw": 200 + index,
            "temperature": 20 + index * 0.01,
            "humidity": 0.01 + index * 0.0001,
            "irradiance_ground": 50 + index,
            "irradiance_atmospheric": 80 + index,
            "wind_speed": 5 + index * 0.02,
            "air_density": 1.2 + index * 0.001,
        },
        columns=CANONICAL_HEADERS,
    )


@pytest.fixture
def preprocessing() -> dict:
    bundle = joblib.load(DEPLOYMENT_DIR / "preprocessing.joblib")
    return bundle


def test_feature_schema_and_order(preprocessing: dict) -> None:
    engineered = make_features(_raw_frame(), preprocessing)
    transformed = transform_features(engineered, preprocessing)
    assert list(transformed.columns) == preprocessing["feature_columns"]
    assert len(transformed.columns) == 291
    assert all(column in engineered.columns for column in BASE_FEATURES)
    assert all(
        f"{base}_lag_{lag}" in engineered.columns
        for base in BASE_FEATURES
        for lag in LAGS
    )
    assert all(
        f"{base}_roll_mean_{window}" in engineered.columns
        for base in BASE_FEATURES
        for window in ROLLING_WINDOWS
    )


def test_notebook_lag_and_rolling_convention(preprocessing: dict) -> None:
    frame = _raw_frame()
    engineered = make_features(frame, preprocessing)
    shifted = engineered["solar_power"].shift(1)
    expected_rolling = shifted.rolling(3, min_periods=2).std()
    assert engineered.loc[24, "solar_power_lag_1"] == engineered.loc[23, "solar_power"]
    assert engineered.loc[24, "solar_power_lag_24"] == engineered.loc[0, "solar_power"]
    assert np.isclose(engineered.loc[24, "solar_power_roll_std_3"], expected_rolling.loc[24])


def test_model_input_dimensions_and_t0(preprocessing: dict) -> None:
    frame = _raw_frame()
    model_input = build_model_input(frame, preprocessing)
    assert model_input.dtype == np.float32
    assert model_input.shape == (1, 24, len(preprocessing["feature_columns"]))
    assert np.array_equal(model_input[0, -1], build_model_input(frame, preprocessing)[0, -1])


def test_no_future_values_are_used(preprocessing: dict) -> None:
    frame = _raw_frame()
    changed_future = frame.copy()
    changed_future.loc[24:, "solar_power_raw"] = 999999
    changed_future.loc[24:, "wind_speed"] = 999999
    first_features = transform_features(make_features(frame, preprocessing), preprocessing)
    changed_features = transform_features(
        make_features(changed_future, preprocessing), preprocessing
    )
    assert np.array_equal(first_features.iloc[23].to_numpy(), changed_features.iloc[23].to_numpy())


def test_preprocessing_artifact_is_not_modified(preprocessing: dict) -> None:
    before = deepcopy(preprocessing)
    build_model_input(_raw_frame(), preprocessing)
    assert preprocessing["feature_columns"] == before["feature_columns"]
    assert preprocessing["sequence_length"] == before["sequence_length"]
    pd.testing.assert_series_equal(preprocessing["train_medians"], before["train_medians"])


def test_no_nan_or_infinity_after_preprocessing(preprocessing: dict) -> None:
    frame = _raw_frame()
    frame.loc[5, "temperature"] = np.nan
    frame.loc[6, "irradiance_ground"] = np.inf
    model_input = prepare_model_input(frame, preprocessing)
    assert np.isfinite(model_input).all()


def test_insufficient_history_is_rejected(preprocessing: dict) -> None:
    with pytest.raises(ValueError, match="tối thiểu 48"):
        build_model_input(_raw_frame(47), preprocessing)


def test_feature_pipeline_does_not_sort_input(preprocessing: dict) -> None:
    frame = _raw_frame()
    frame.loc[10, "timestamp"] = frame.loc[9, "timestamp"]
    with pytest.raises(ValueError, match="tăng dần"):
        build_model_input(frame, preprocessing)
