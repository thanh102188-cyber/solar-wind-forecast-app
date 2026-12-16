"""Validated loading of the trusted deployment artifact bundle."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import torch

from src.config import DEPLOYMENT_DIR
from src.exceptions import ArtifactCompatibilityError, ArtifactError, ConfigurationError
from src.model import PIBHTFNet


REQUIRED_CONFIG_KEYS = {
    "target_bases",
    "horizons",
    "forecast_horizon_hours",
    "uncertainty_method",
}
REQUIRED_PREPROCESSING_KEYS = {
    "feature_columns",
    "target_columns",
    "horizons",
    "train_q01",
    "train_q99",
    "train_medians",
    "scaler",
    "solar_capacity_proxy",
    "wind_capacity_proxy",
    "q_std",
    "sequence_length",
    "conformal_method",
}
REQUIRED_CHECKPOINT_KEYS = {
    "state_dict",
    "input_dim",
    "output_dim",
    "feature_columns",
    "target_columns",
    "branch_indices",
    "horizons",
    "hidden",
    "dropout",
}
EXPECTED_TARGET_BASES = ["solar_power", "wind_power"]
EXPECTED_HORIZONS = list(range(1, 25))
EXPECTED_UNCERTAINTY_METHODS = [
    "heteroscedastic_nll",
    "mc_dropout",
    "standardized_conformal_prediction",
]
EXPECTED_HIDDEN = 96
EXPECTED_DROPOUT = 0.10


@dataclass(frozen=True)
class DeploymentBundle:
    """Loaded model and deployment metadata."""

    model: PIBHTFNet
    preprocessing: dict[str, Any]
    config: dict[str, Any]
    checkpoint: dict[str, Any]
    device: torch.device


def _artifact_path(deployment_dir: Path, filename: str) -> Path:
    root = deployment_dir.resolve()
    path = (root / filename).resolve()
    if path.parent != root:
        raise ArtifactError(f"Artifact không hợp lệ ngoài thư mục deployment: {filename}")
    if not path.is_file():
        raise ArtifactError(f"Thiếu artifact bắt buộc: {path.name}")
    return path


def _require_mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ArtifactCompatibilityError(f"{label} không có cấu trúc object hợp lệ.")
    return value


def _validate_config(config: dict[str, Any]) -> None:
    missing = REQUIRED_CONFIG_KEYS - config.keys()
    if missing:
        raise ConfigurationError(f"config.json thiếu trường: {sorted(missing)}")
    if config["target_bases"] != EXPECTED_TARGET_BASES:
        raise ConfigurationError("target_bases trong config.json không tương thích.")
    if config["horizons"] != EXPECTED_HORIZONS:
        raise ConfigurationError("horizons trong config.json không tương thích.")
    if config["forecast_horizon_hours"] != 24:
        raise ConfigurationError("forecast_horizon_hours phải bằng 24.")
    if config["uncertainty_method"] != EXPECTED_UNCERTAINTY_METHODS:
        raise ConfigurationError("uncertainty_method trong config.json không tương thích.")


def _validate_preprocessing(preprocessing: dict[str, Any]) -> None:
    missing = REQUIRED_PREPROCESSING_KEYS - preprocessing.keys()
    if missing:
        raise ArtifactCompatibilityError(
            f"preprocessing.joblib thiếu trường: {sorted(missing)}"
        )
    feature_columns = preprocessing["feature_columns"]
    target_columns = preprocessing["target_columns"]
    if not isinstance(feature_columns, list) or not feature_columns:
        raise ArtifactCompatibilityError("feature_columns trong preprocessing không hợp lệ.")
    if not isinstance(target_columns, list) or not target_columns:
        raise ArtifactCompatibilityError("target_columns trong preprocessing không hợp lệ.")
    expected_targets = [
        f"{target}_h{horizon}"
        for target in EXPECTED_TARGET_BASES
        for horizon in EXPECTED_HORIZONS
    ]
    if target_columns != expected_targets:
        raise ArtifactCompatibilityError("target_columns trong preprocessing không tương thích.")
    if preprocessing["horizons"] != EXPECTED_HORIZONS:
        raise ArtifactCompatibilityError("horizons trong preprocessing không tương thích.")
    if preprocessing["sequence_length"] != 24:
        raise ArtifactCompatibilityError("sequence_length trong preprocessing phải bằng 24.")


def _validate_checkpoint(
    checkpoint: dict[str, Any], preprocessing: dict[str, Any]
) -> None:
    missing = REQUIRED_CHECKPOINT_KEYS - checkpoint.keys()
    if missing:
        raise ArtifactCompatibilityError(f"Checkpoint thiếu trường: {sorted(missing)}")
    feature_columns = preprocessing["feature_columns"]
    target_columns = preprocessing["target_columns"]
    if checkpoint["input_dim"] != len(feature_columns):
        raise ArtifactCompatibilityError("input_dim của checkpoint không tương thích.")
    if checkpoint["output_dim"] != len(target_columns):
        raise ArtifactCompatibilityError("output_dim của checkpoint không tương thích.")
    if checkpoint["feature_columns"] != feature_columns:
        raise ArtifactCompatibilityError("feature_columns giữa checkpoint và preprocessing khác nhau.")
    if checkpoint["target_columns"] != target_columns:
        raise ArtifactCompatibilityError("target_columns giữa checkpoint và preprocessing khác nhau.")
    if checkpoint["horizons"] != EXPECTED_HORIZONS:
        raise ArtifactCompatibilityError("horizons của checkpoint không tương thích.")
    if checkpoint["hidden"] != EXPECTED_HIDDEN or checkpoint["dropout"] != EXPECTED_DROPOUT:
        raise ArtifactCompatibilityError("hidden/dropout của checkpoint không tương thích.")
    _validate_branches(checkpoint["branch_indices"], len(feature_columns))


def _validate_branches(branches: Any, input_dim: int) -> None:
    if not isinstance(branches, dict) or set(branches) != {"solar", "wind", "time", "cross"}:
        raise ArtifactCompatibilityError("branch_indices phải gồm solar, wind, time và cross.")
    indices: list[int] = []
    for name in ("solar", "wind", "time", "cross"):
        values = branches[name]
        if not isinstance(values, list) or any(not isinstance(index, int) for index in values):
            raise ArtifactCompatibilityError(f"branch_indices.{name} không hợp lệ.")
        indices.extend(values)
    if sorted(indices) != list(range(input_dim)):
        raise ArtifactCompatibilityError("branch_indices không phân hoạch đúng toàn bộ feature schema.")


def _load_checkpoint(path: Path, device: torch.device) -> dict[str, Any]:
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        checkpoint = torch.load(path, map_location=device)
    return _require_mapping(checkpoint, "PI_BHTF.pt")


def load_deployment(
    deployment_dir: Path | str = DEPLOYMENT_DIR,
    device: str | torch.device | None = None,
) -> DeploymentBundle:
    """Load and validate all deployment artifacts with strict model weights."""

    if not torch.cuda.is_available() and str(device).startswith("cuda"):
        raise ConfigurationError("CUDA được yêu cầu nhưng không khả dụng trong môi trường hiện tại.")
    target_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    root = Path(deployment_dir)
    checkpoint_path = _artifact_path(root, "PI_BHTF.pt")
    preprocessing_path = _artifact_path(root, "preprocessing.joblib")
    config_path = _artifact_path(root, "config.json")

    try:
        config = _require_mapping(json.loads(config_path.read_text(encoding="utf-8")), "config.json")
    except json.JSONDecodeError as error:
        raise ConfigurationError("config.json không phải JSON hợp lệ.") from error
    _validate_config(config)

    try:
        preprocessing = _require_mapping(joblib.load(preprocessing_path), "preprocessing.joblib")
    except Exception as error:
        if isinstance(error, ArtifactCompatibilityError):
            raise
        raise ArtifactError("Không thể đọc preprocessing.joblib.") from error
    _validate_preprocessing(preprocessing)
    checkpoint = _load_checkpoint(checkpoint_path, target_device)
    _validate_checkpoint(checkpoint, preprocessing)

    model = PIBHTFNet(
        checkpoint["input_dim"],
        checkpoint["output_dim"],
        checkpoint["branch_indices"],
        hidden=checkpoint["hidden"],
        dropout=checkpoint["dropout"],
    ).to(target_device)
    try:
        model.load_state_dict(checkpoint["state_dict"], strict=True)
    except (RuntimeError, TypeError, ValueError) as error:
        raise ArtifactCompatibilityError(
            "state_dict của PI_BHTF.pt không tương thích với PIBHTFNet."
        ) from error
    model.eval()
    return DeploymentBundle(model, preprocessing, config, checkpoint, target_device)
