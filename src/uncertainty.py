"""Monte Carlo Dropout and standardized conformal uncertainty utilities."""

from __future__ import annotations

from collections.abc import Sequence
from threading import RLock
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn


DEFAULT_MC_SAMPLES = 40
INTERVAL_LEVEL = 0.90
NORMALIZED_MIN = 0.0
NORMALIZED_MAX = 1.5
_MODEL_LOCK = RLock()


class UncertaintyError(ValueError):
    """Raised when uncertainty metadata or tensors are incompatible."""


def _as_numpy(value: Any, name: str) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    array = np.asarray(value, dtype=np.float64)
    if not np.isfinite(array).all():
        raise UncertaintyError(f"{name} chứa NaN hoặc Infinity.")
    return array


def _validate_mc_samples(samples: int) -> None:
    if not isinstance(samples, int) or not 30 <= samples <= 50:
        raise UncertaintyError("mc_dropout_samples phải nằm trong khoảng 30 đến 50.")


def mc_dropout_predict(
    model: nn.Module,
    model_input: torch.Tensor,
    samples: int = DEFAULT_MC_SAMPLES,
) -> tuple[np.ndarray, np.ndarray]:
    """Run MC Dropout while preserving model state and BatchNorm eval mode."""

    _validate_mc_samples(samples)
    if model_input.ndim != 2:
        raise UncertaintyError("PIBHTFNet inference input phải có shape (batch, input_dim).")
    if not torch.is_floating_point(model_input):
        model_input = model_input.float()
    if not torch.isfinite(model_input).all():
        raise UncertaintyError("Input cho MC Dropout chứa NaN hoặc Infinity.")

    with _MODEL_LOCK:
        states = {module: module.training for module in model.modules()}
        try:
            model.eval()
            for module in model.modules():
                if isinstance(module, nn.Dropout):
                    module.train()
            means: list[np.ndarray] = []
            logvars: list[np.ndarray] = []
            with torch.inference_mode():
                for _ in range(samples):
                    output = model(model_input)
                    if not isinstance(output, (tuple, list)) or len(output) != 2:
                        raise UncertaintyError(
                            "PIBHTFNet phải trả về mean và log-variance."
                        )
                    mean, logvar = output
                    if mean.shape != logvar.shape or mean.ndim != 2:
                        raise UncertaintyError(
                            "Mean và log-variance phải cùng shape (batch, targets)."
                        )
                    means.append(_as_numpy(mean, "mean"))
                    logvars.append(_as_numpy(logvar, "log-variance"))
            return np.stack(means), np.stack(logvars)
        finally:
            for module, training in states.items():
                module.train(training)


def compute_uncertainty(
    mc_means: Any,
    mc_logvars: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply the notebook's epistemic/aleatoric uncertainty formula."""

    means = _as_numpy(mc_means, "MC means")
    logvars = _as_numpy(mc_logvars, "MC log-variances")
    if means.ndim != 3 or logvars.shape != means.shape:
        raise UncertaintyError("MC means và MC log-variances phải có cùng shape (samples, batch, targets).")
    prediction = means.mean(axis=0)
    epistemic_variance = means.var(axis=0)
    aleatoric_variance = np.exp(logvars).mean(axis=0)
    total_std = np.sqrt(np.maximum(epistemic_variance + aleatoric_variance, 1e-8))
    return prediction, epistemic_variance, aleatoric_variance, total_std


def resolve_q_std(
    preprocessing: dict[str, Any],
    target_columns: Sequence[str],
) -> np.ndarray:
    """Resolve conformal calibration values in the checkpoint target order."""

    if "q_std" not in preprocessing:
        raise UncertaintyError("Thiếu q_std calibration artifact; không thể tạo interval 90%.")
    value = preprocessing["q_std"]
    if isinstance(value, pd.Series):
        if list(value.index) != list(target_columns):
            raise UncertaintyError("Index q_std không khớp target_columns của checkpoint.")
        array = value.to_numpy(dtype=np.float64)
    else:
        array = _as_numpy(value, "q_std").reshape(-1)
    if array.shape != (len(target_columns),):
        raise UncertaintyError("Shape q_std không khớp số target của checkpoint.")
    if np.any(array < 0):
        raise UncertaintyError("q_std không được chứa giá trị âm.")
    return array


def standardized_conformal_interval(
    prediction: Any,
    total_std: Any,
    q_std: Any,
    *,
    clip_normalized: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create normalized standardized-conformal intervals."""

    mean = _as_numpy(prediction, "prediction")
    std = _as_numpy(total_std, "total_std")
    calibration = _as_numpy(q_std, "q_std").reshape(-1)
    if mean.ndim != 2 or std.shape != mean.shape:
        raise UncertaintyError("prediction và total_std phải có shape (batch, targets).")
    if calibration.shape != (mean.shape[1],):
        raise UncertaintyError("q_std không khớp số target của prediction.")
    if np.any(std < 0) or np.any(calibration < 0):
        raise UncertaintyError("total_std và q_std không được âm.")
    lower = mean - calibration.reshape(1, -1) * std
    upper = mean + calibration.reshape(1, -1) * std
    if clip_normalized:
        mean = np.clip(mean, NORMALIZED_MIN, NORMALIZED_MAX)
        lower = np.clip(lower, NORMALIZED_MIN, NORMALIZED_MAX)
        upper = np.clip(upper, NORMALIZED_MIN, NORMALIZED_MAX)
    if not np.isfinite(np.concatenate([mean, lower, upper], axis=1)).all():
        raise UncertaintyError("Prediction interval chứa NaN hoặc Infinity.")
    return mean, lower, upper
