"""PI-BHTF inference orchestration and forecast result formatting."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.baselines import RecurrentModel, predict_baseline
from src.features import build_model_input
from src.config import DEPLOYMENT_DIR
from src.model_loader import DeploymentBundle, load_deployment
from src.uncertainty import (
    DEFAULT_MC_SAMPLES,
    compute_uncertainty,
    mc_dropout_predict,
    resolve_q_std,
    standardized_conformal_interval,
)


class InferenceError(ValueError):
    """Raised when inference inputs or deployment metadata are incompatible."""


@dataclass(frozen=True)
class ForecastResult:
    """Forecast table together with reproducibility metadata."""

    dataframe: pd.DataFrame
    metadata: dict[str, Any]

    @property
    def forecast(self) -> pd.DataFrame:
        """Alias for the forecast DataFrame."""

        return self.dataframe


def _mc_samples(bundle: DeploymentBundle, override: int | None) -> int:
    configured = bundle.config.get("mc_dropout_samples", DEFAULT_MC_SAMPLES)
    samples = configured if override is None else override
    if not isinstance(samples, int) or not 30 <= samples <= 50:
        raise InferenceError("mc_dropout_samples phải nằm trong khoảng 30 đến 50.")
    return samples


def _target_layout(bundle: DeploymentBundle) -> tuple[list[str], list[int]]:
    target_columns = bundle.checkpoint["target_columns"]
    horizons = bundle.checkpoint["horizons"]
    expected = [
        f"{target}_h{horizon}"
        for target in ("solar_power", "wind_power")
        for horizon in horizons
    ]
    if target_columns != expected:
        raise InferenceError("Target mapping của checkpoint không tương thích.")
    if len(target_columns) != len(horizons) * 2:
        raise InferenceError("Số target không khớp số horizon Solar/Wind.")
    return target_columns, horizons


def _capacity(preprocessing: dict[str, Any], key: str) -> float:
    value = preprocessing.get(key)
    if not isinstance(value, (int, float, np.number)) or not np.isfinite(value) or value <= 0:
        raise InferenceError(f"{key} trong preprocessing không hợp lệ.")
    return float(value)


def _format_forecast(
    prediction: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    t0: pd.Timestamp,
    horizons: list[int],
    preprocessing: dict[str, Any],
) -> pd.DataFrame:
    if prediction.shape != (1, len(horizons) * 2):
        raise InferenceError(f"Shape prediction không đúng: {prediction.shape}.")
    solar_capacity = _capacity(preprocessing, "solar_capacity_proxy")
    wind_capacity = _capacity(preprocessing, "wind_capacity_proxy")
    solar = slice(0, len(horizons))
    wind = slice(len(horizons), len(horizons) * 2)
    frame = pd.DataFrame(
        {
            "forecast_time": [t0 + pd.Timedelta(hours=horizon) for horizon in horizons],
            "solar_prediction": prediction[0, solar] * solar_capacity,
            "solar_lower_90": lower[0, solar] * solar_capacity,
            "solar_upper_90": upper[0, solar] * solar_capacity,
            "wind_prediction": prediction[0, wind] * wind_capacity,
            "wind_lower_90": lower[0, wind] * wind_capacity,
            "wind_upper_90": upper[0, wind] * wind_capacity,
        }
    )
    if not np.isfinite(frame.iloc[:, 1:].to_numpy(dtype=float)).all():
        raise InferenceError("Forecast result chứa NaN hoặc Infinity.")
    for target in ("solar", "wind"):
        if not (
            (frame[f"{target}_lower_90"] <= frame[f"{target}_prediction"])
            & (frame[f"{target}_prediction"] <= frame[f"{target}_upper_90"])
        ).all():
            raise InferenceError(f"Khoảng dự báo {target} không bao quanh prediction.")
    return frame


def run_inference(
    dataframe: pd.DataFrame,
    bundle: DeploymentBundle | None = None,
    *,
    deployment_dir: str | None = None,
    device: str | torch.device | None = None,
    mc_samples: int | None = None,
    baselines: dict[str, RecurrentModel] | None = None,
) -> ForecastResult:
    """Run the complete validated-data to forecast pipeline."""

    started = perf_counter()
    if bundle is None:
        bundle = load_deployment(deployment_dir or DEPLOYMENT_DIR, device)
    target_columns, horizons = _target_layout(bundle)
    samples = _mc_samples(bundle, mc_samples)
    q_std = resolve_q_std(bundle.preprocessing, target_columns)
    if len(dataframe) == 0 or "timestamp" not in dataframe:
        raise InferenceError("Validated DataFrame phải có dữ liệu và cột timestamp.")
    t0 = pd.Timestamp(dataframe["timestamp"].iloc[-1])
    try:
        model_array = build_model_input(dataframe, bundle.preprocessing)
        model_input = torch.from_numpy(model_array[:, -1, :]).to(bundle.device)
        mc_means, mc_variances = mc_dropout_predict(bundle.model, model_input, samples)
        prediction, _, _, total_std = compute_uncertainty(mc_means, mc_variances)
        prediction, lower, upper = standardized_conformal_interval(
            prediction, total_std, q_std, clip_normalized=True
        )
    except (ValueError, RuntimeError) as error:
        if isinstance(error, InferenceError):
            raise
        raise InferenceError(f"Không thể thực hiện inference: {error}") from error

    forecast = _format_forecast(
        prediction,
        lower,
        upper,
        t0,
        horizons,
        bundle.preprocessing,
    )
    for name, model in (baselines or {}).items():
        values = predict_baseline(model, model_array)
        for target, series in zip(("solar", "wind"), values):
            capacity = _capacity(bundle.preprocessing, f"{target}_capacity_proxy")
            forecast[f"{target}_{name}"] = series * capacity
    checkpoint = bundle.checkpoint
    metadata = {
        "t0": t0,
        "forecast_horizons": horizons,
        "model_version": checkpoint.get("model_version", checkpoint.get("name")),
        "device": str(bundle.device),
        "mc_dropout_samples": samples,
        "prediction_interval_level": 0.90,
        "inference_duration_seconds": perf_counter() - started,
    }
    return ForecastResult(forecast, metadata)


def infer(*args: Any, **kwargs: Any) -> ForecastResult:
    """Short alias for ``run_inference``."""

    return run_inference(*args, **kwargs)
