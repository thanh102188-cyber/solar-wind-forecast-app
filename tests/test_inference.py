"""Tests for inference result mapping and integration behavior."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pd = pytest.importorskip("pandas")
joblib = pytest.importorskip("joblib")

from src.excel_io import CANONICAL_HEADERS
from src.inference import _format_forecast, run_inference
from src.model_loader import load_deployment


ROOT = Path(__file__).parents[1]
DEPLOYMENT_DIR = ROOT / "artifacts" / "deployment"


def _raw_frame(rows: int = 48) -> pd.DataFrame:
    values = np.arange(rows, dtype=float)
    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01", periods=rows, freq="h"),
            "solar_power_raw": 100 + values,
            "wind_power_raw": 200 + values,
            "temperature": 20 + values * 0.01,
            "humidity": 0.01 + values * 0.0001,
            "irradiance_ground": 50 + values,
            "irradiance_atmospheric": 80 + values,
            "wind_speed": 5 + values * 0.02,
            "air_density": 1.2 + values * 0.001,
        },
        columns=CANONICAL_HEADERS,
    )


def test_forecast_format_and_capacity_scaling() -> None:
    horizons = [1, 2]
    prediction = np.array([[0.5, 0.75, 0.25, 0.4]])
    lower = np.array([[0.4, 0.7, 0.2, 0.3]])
    upper = np.array([[0.6, 0.8, 0.3, 0.5]])
    frame = _format_forecast(
        prediction,
        lower,
        upper,
        pd.Timestamp("2026-01-01 00:00"),
        horizons,
        {"solar_capacity_proxy": 100.0, "wind_capacity_proxy": 200.0},
    )
    assert list(frame.columns) == [
        "forecast_time",
        "solar_prediction",
        "solar_lower_90",
        "solar_upper_90",
        "wind_prediction",
        "wind_lower_90",
        "wind_upper_90",
    ]
    assert frame.loc[0, "solar_prediction"] == 50.0
    assert frame.loc[1, "wind_prediction"] == 80.0
    assert frame.loc[0, "forecast_time"] == pd.Timestamp("2026-01-01 01:00")


def test_run_inference_unit_mapping_and_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    horizons = list(range(1, 25))
    targets = [
        f"{target}_h{horizon}"
        for target in ("solar_power", "wind_power")
        for horizon in horizons
    ]
    model = torch.nn.Linear(2, 2)
    bundle = SimpleNamespace(
        model=model,
        preprocessing={
            "q_std": np.full(48, 0.1),
            "solar_capacity_proxy": 100.0,
            "wind_capacity_proxy": 200.0,
        },
        config={"mc_dropout_samples": 30},
        checkpoint={
            "target_columns": targets,
            "horizons": horizons,
            "name": "PI-BHTF",
        },
        device=torch.device("cpu"),
    )
    before = {key: value.detach().clone() for key, value in model.state_dict().items()}
    monkeypatch.setattr(
        "src.inference.build_model_input",
        lambda dataframe, preprocessing: np.zeros((1, 24, 2), dtype=np.float32),
    )
    monkeypatch.setattr(
        "src.inference.mc_dropout_predict",
        lambda model, model_input, samples: (
            np.zeros((samples, 1, 48), dtype=np.float64),
            np.zeros((samples, 1, 48), dtype=np.float64),
        ),
    )
    result = run_inference(_raw_frame(), bundle)
    assert len(result.dataframe) == 24
    assert result.dataframe["forecast_time"].iloc[0] == pd.Timestamp("2026-01-03 00:00")
    assert result.dataframe["forecast_time"].iloc[-1] == pd.Timestamp("2026-01-03 23:00")
    assert result.metadata["t0"] == pd.Timestamp("2026-01-02 23:00")
    assert result.metadata["forecast_horizons"] == horizons
    assert result.metadata["model_version"] == "PI-BHTF"
    assert result.metadata["mc_dropout_samples"] == 30
    assert np.isfinite(result.dataframe.iloc[:, 1:].to_numpy(dtype=float)).all()
    for key, value in model.state_dict().items():
        assert torch.equal(value, before[key])


def test_run_inference_requires_calibration_artifact() -> None:
    horizons = list(range(1, 25))
    targets = [
        f"{target}_h{horizon}"
        for target in ("solar_power", "wind_power")
        for horizon in horizons
    ]
    bundle = SimpleNamespace(
        model=torch.nn.Linear(2, 2),
        preprocessing={
            "solar_capacity_proxy": 100.0,
            "wind_capacity_proxy": 200.0,
        },
        config={"mc_dropout_samples": 30},
        checkpoint={"target_columns": targets, "horizons": horizons},
        device=torch.device("cpu"),
    )
    with pytest.raises(ValueError, match="q_std"):
        run_inference(_raw_frame(), bundle)


@pytest.mark.integration
def test_real_model_integration_if_artifacts_are_available() -> None:
    bundle = load_deployment(DEPLOYMENT_DIR, device="cpu")
    result = run_inference(_raw_frame(), bundle, mc_samples=30)
    assert len(result.dataframe) == 24
    assert result.metadata["forecast_horizons"] == list(range(1, 25))
    assert result.metadata["mc_dropout_samples"] == 30
    assert np.isfinite(result.dataframe.iloc[:, 1:].to_numpy()).all()
    assert result.dataframe["forecast_time"].iloc[0] == pd.Timestamp("2026-01-03 00:00")
    for target in ("solar", "wind"):
        assert (result.dataframe[f"{target}_lower_90"] <= result.dataframe[f"{target}_prediction"]).all()
        assert (result.dataframe[f"{target}_prediction"] <= result.dataframe[f"{target}_upper_90"]).all()
