"""Training-parity feature engineering and preprocessing pipeline."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from src.excel_io import CANONICAL_HEADERS


BASE_FEATURES = [
    "solar_power",
    "wind_power",
    "total_power",
    "wind_speed",
    "air_density",
    "temperature",
    "humidity",
    "specific_humidity",
    "relative_humidity",
    "irradiance_ground",
    "irradiance_atmospheric",
]
LAGS = [1, 2, 3, 6, 12, 24]
ROLLING_WINDOWS = [3, 6, 12, 24]
SEQUENCE_LENGTH = 24
MINIMUM_HISTORY_ROWS = 48


class FeatureEngineeringError(ValueError):
    """Raised when input data or preprocessing metadata is incompatible."""


def _require_preprocessing(preprocessing: Mapping[str, Any]) -> None:
    required = {
        "feature_columns",
        "train_q01",
        "train_q99",
        "train_medians",
        "scaler",
        "solar_capacity_proxy",
        "wind_capacity_proxy",
        "sequence_length",
    }
    missing = sorted(required - preprocessing.keys())
    if missing:
        raise FeatureEngineeringError(
            f"Preprocessing artifact thiếu trường: {', '.join(missing)}."
        )
    if preprocessing["sequence_length"] != SEQUENCE_LENGTH:
        raise FeatureEngineeringError("sequence_length không tương thích với notebook.")
    feature_columns = preprocessing["feature_columns"]
    if not isinstance(feature_columns, list) or not feature_columns:
        raise FeatureEngineeringError("feature_columns trong preprocessing không hợp lệ.")
    for key in ("solar_capacity_proxy", "wind_capacity_proxy"):
        value = preprocessing[key]
        if not isinstance(value, (int, float, np.number)) or not np.isfinite(value):
            raise FeatureEngineeringError(f"{key} trong preprocessing không hợp lệ.")
        if value <= 0:
            raise FeatureEngineeringError(f"{key} trong preprocessing phải lớn hơn 0.")


def _validate_input(dataframe: pd.DataFrame) -> None:
    missing = [column for column in CANONICAL_HEADERS if column not in dataframe.columns]
    if missing:
        raise FeatureEngineeringError(f"DataFrame thiếu cột canonical: {', '.join(missing)}.")
    if len(dataframe) < MINIMUM_HISTORY_ROWS:
        raise FeatureEngineeringError(
            f"Cần tối thiểu {MINIMUM_HISTORY_ROWS} dòng lịch sử để tạo input model."
        )
    if not pd.api.types.is_datetime64_any_dtype(dataframe["timestamp"]):
        raise FeatureEngineeringError("Cột timestamp phải có dtype thời gian.")
    if dataframe["timestamp"].isna().any():
        raise FeatureEngineeringError("Cột timestamp không được chứa NaN.")
    if (
        not dataframe["timestamp"].is_monotonic_increasing
        or dataframe["timestamp"].duplicated().any()
    ):
        raise FeatureEngineeringError("Timestamp phải tăng dần; pipeline không tự sắp xếp dữ liệu.")
    for column in CANONICAL_HEADERS[1:]:
        if not pd.api.types.is_numeric_dtype(dataframe[column]):
            raise FeatureEngineeringError(f"Cột {column} phải có dtype số.")


def _prepare_raw_features(
    dataframe: pd.DataFrame,
    preprocessing: Mapping[str, Any],
) -> pd.DataFrame:
    """Reproduce the notebook's raw derived feature preparation."""

    out = dataframe.loc[:, list(CANONICAL_HEADERS)].copy()
    # The training workbook contained the same elapsed-hour field twice after
    # merging solar and wind sources.  The public Excel contract deliberately
    # does not expose that implementation detail, so reconstruct it from the
    # uploaded timestamp when the saved feature schema still requires it.
    trained_columns = preprocessing.get("feature_columns", ())
    legacy_hour_columns = ("hour_index_x", "hour_index_y")
    required_legacy_hours = [
        column for column in legacy_hour_columns if column in trained_columns
    ]
    if required_legacy_hours:
        median = preprocessing.get("train_medians", {}).get("hour_index_x", 0.0)
        elapsed_hours = (
            out["timestamp"] - out["timestamp"].iloc[0]
        ).dt.total_seconds() / 3600.0
        reconstructed = float(median) + elapsed_hours
        for column in required_legacy_hours:
            out[column] = reconstructed.astype(float)
    solar_capacity = float(preprocessing["solar_capacity_proxy"])
    wind_capacity = float(preprocessing["wind_capacity_proxy"])
    total_capacity = solar_capacity + wind_capacity

    meteorology_defaults = {
        "air_density": 1.225,
        "wind_speed": 0.0,
        "temperature": 25.0,
        "humidity": 0.01,
        "irradiance_ground": 0.0,
        "irradiance_atmospheric": 0.0,
    }
    for column, default in meteorology_defaults.items():
        out[column] = out[column].interpolate(limit_direction="both").fillna(default)

    out["solar_power"] = (
        out["solar_power_raw"] / solar_capacity
    ).clip(0, 1.5)
    out["wind_power"] = (out["wind_power_raw"] / wind_capacity).clip(0, 1.5)
    out["total_power"] = (
        out["solar_power_raw"].fillna(0) + out["wind_power_raw"].fillna(0)
    ) / total_capacity
    out["total_power"] = out["total_power"].clip(0, 1.5)
    out["specific_humidity"] = out["humidity"].clip(0, 0.05)
    out["relative_humidity"] = (out["specific_humidity"] * 100).clip(0, 2.0)
    return out


def make_features(dataframe: pd.DataFrame, preprocessing: Mapping[str, Any]) -> pd.DataFrame:
    """Create the exact feature columns used during notebook training."""

    _validate_input(dataframe)
    out = _prepare_raw_features(dataframe, preprocessing)
    timestamp = out["timestamp"]
    out["hour_sin"] = np.sin(2 * np.pi * timestamp.dt.hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * timestamp.dt.hour / 24)
    out["dayofyear_sin"] = np.sin(2 * np.pi * timestamp.dt.dayofyear / 366)
    out["dayofyear_cos"] = np.cos(2 * np.pi * timestamp.dt.dayofyear / 366)
    out["month_sin"] = np.sin(2 * np.pi * timestamp.dt.month / 12)
    out["month_cos"] = np.cos(2 * np.pi * timestamp.dt.month / 12)
    out["is_daylight_proxy"] = (out["irradiance_ground"].fillna(0) > 0).astype(float)

    for column in BASE_FEATURES:
        if column not in out:
            out[column] = np.nan
        out[f"missing_{column}"] = out[column].isna().astype(float)
        for lag in LAGS:
            out[f"{column}_lag_{lag}"] = out[column].shift(lag)
        shifted = out[column].shift(1)
        for window in ROLLING_WINDOWS:
            rolling = shifted.rolling(window, min_periods=max(2, window // 2))
            out[f"{column}_roll_mean_{window}"] = rolling.mean()
            out[f"{column}_roll_std_{window}"] = rolling.std()
            out[f"{column}_roll_min_{window}"] = rolling.min()
            out[f"{column}_roll_max_{window}"] = rolling.max()
        out[f"{column}_ramp_1"] = out[column] - out[column].shift(1)
        out[f"{column}_volatility_6"] = out[column].shift(1).rolling(
            6, min_periods=3
        ).std()

    out["irradiance_temperature_interaction"] = (
        out["irradiance_ground"] * out["temperature"]
    )
    out["irradiance_humidity_interaction"] = (
        out["irradiance_ground"] * out["humidity"]
    )
    out["wind_speed_air_density_interaction"] = (
        out["wind_speed"] * out["air_density"]
    )
    out["wind_speed_squared"] = out["wind_speed"] ** 2
    out["wind_speed_cubed"] = out["wind_speed"] ** 3
    out["density_adjusted_wind_speed_cubed"] = (
        out["air_density"] * out["wind_speed"] ** 3
    )
    out["solar_irradiance_gate"] = 1 / (
        1 + np.exp(-0.02 * (out["irradiance_ground"].fillna(0) - 20))
    )
    out["wind_power_curve_basis"] = 1 / (
        1 + np.exp(-(out["wind_speed"].fillna(0) - 7))
    )
    out["low_irradiance_regime"] = (
        out["irradiance_ground"].fillna(0) <= 20
    ).astype(float)
    out["high_wind_regime"] = (out["wind_speed"].fillna(0) >= 12).astype(float)
    return out


def _signed_log1p(values: pd.DataFrame) -> pd.DataFrame:
    values = values.astype(float).replace([np.inf, -np.inf], np.nan)
    return np.sign(values) * np.log1p(np.abs(values))


def transform_features(
    feature_frame: pd.DataFrame,
    preprocessing: Mapping[str, Any],
) -> pd.DataFrame:
    """Apply saved clipping, imputation and scaler without fitting anything."""

    _require_preprocessing(preprocessing)
    feature_columns = preprocessing["feature_columns"]
    missing = [column for column in feature_columns if column not in feature_frame]
    if missing:
        raise FeatureEngineeringError(
            f"Feature engineering thiếu trained feature: {', '.join(missing)}."
        )
    values = feature_frame.loc[:, feature_columns].copy()
    quantile_low = preprocessing["train_q01"]
    quantile_high = preprocessing["train_q99"]
    medians = preprocessing["train_medians"]
    clipped = values.clip(quantile_low, quantile_high, axis=1)
    clipped = clipped.replace([np.inf, -np.inf], np.nan)
    transformed = _signed_log1p(clipped.fillna(medians))
    scaler = preprocessing["scaler"]
    try:
        scaled = scaler.transform(transformed)
    except Exception as error:
        raise FeatureEngineeringError("Scaler trong preprocessing không tương thích.") from error
    result = pd.DataFrame(scaled, columns=feature_columns, index=feature_frame.index)
    if not np.isfinite(result.to_numpy(dtype=float)).all():
        raise FeatureEngineeringError("Feature sau preprocessing chứa NaN hoặc Infinity.")
    return result


def make_sequences(array: Any, sequence_length: int = SEQUENCE_LENGTH) -> np.ndarray:
    """Create sequences with the same first-row padding as the notebook."""

    values = np.asarray(array, dtype=np.float32)
    if values.ndim != 2 or len(values) == 0:
        raise FeatureEngineeringError("Input sequence phải là ma trận 2 chiều không rỗng.")
    padding = np.repeat(values[:1], sequence_length - 1, axis=0)
    padded = np.vstack([padding, values])
    return np.stack(
        [padded[index : index + sequence_length] for index in range(len(values))]
    ).astype("float32")


def build_model_input(
    dataframe: pd.DataFrame,
    preprocessing: Mapping[str, Any],
) -> np.ndarray:
    """Return the final t0 sequence as ``(1, 24, input_dim)`` float32."""

    _require_preprocessing(preprocessing)
    engineered = make_features(dataframe, preprocessing)
    transformed = transform_features(engineered, preprocessing)
    sequences = make_sequences(
        transformed.to_numpy(dtype=np.float32), preprocessing["sequence_length"]
    )
    model_input = sequences[-1:]
    expected_shape = (
        1,
        preprocessing["sequence_length"],
        len(preprocessing["feature_columns"]),
    )
    if model_input.shape != expected_shape:
        raise FeatureEngineeringError(
            f"Kích thước input model không đúng: nhận {model_input.shape}, cần {expected_shape}."
        )
    if not np.isfinite(model_input).all():
        raise FeatureEngineeringError("Input model chứa NaN hoặc Infinity.")
    return model_input.astype(np.float32, copy=False)


def prepare_model_input(
    dataframe: pd.DataFrame,
    preprocessing: Mapping[str, Any],
) -> np.ndarray:
    """Alias for building the model input at t0."""

    return build_model_input(dataframe, preprocessing)
