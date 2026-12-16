"""Unit tests for MC Dropout and conformal uncertainty."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.uncertainty import (
    UncertaintyError,
    compute_uncertainty,
    mc_dropout_predict,
    resolve_q_std,
    standardized_conformal_interval,
)


class MockPIModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(2, 2, bias=False)
        self.dropout = torch.nn.Dropout(0.5)
        self.batch_norm = torch.nn.BatchNorm1d(2)
        with torch.no_grad():
            self.linear.weight.copy_(torch.eye(2))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        values = self.linear(x)
        values = self.batch_norm(values)
        values = self.dropout(values)
        return values, torch.zeros_like(values)


def test_uncertainty_formula() -> None:
    means = np.array([[[1.0, 2.0]], [[3.0, 4.0]]])
    logvars = np.ones_like(means) * np.log(2.0)
    prediction, epistemic, aleatoric, total_std = compute_uncertainty(means, logvars)
    np.testing.assert_allclose(prediction, [[2.0, 3.0]])
    np.testing.assert_allclose(epistemic, [[1.0, 1.0]])
    np.testing.assert_allclose(aleatoric, [[2.0, 2.0]])
    np.testing.assert_allclose(total_std, np.sqrt([[3.0, 3.0]]))


def test_mc_dropout_preserves_parameters_and_batch_norm_eval() -> None:
    model = MockPIModel()
    model.eval()
    before = {key: value.detach().clone() for key, value in model.state_dict().items()}
    means, logvars = mc_dropout_predict(model, torch.ones(1, 2), samples=30)
    assert means.shape == (30, 1, 2)
    assert logvars.shape == (30, 1, 2)
    assert model.training is False
    assert model.batch_norm.training is False
    for key, value in model.state_dict().items():
        assert torch.equal(value, before[key])


def test_q_std_mapping_and_shape() -> None:
    targets = ["solar_power_h1", "wind_power_h1"]
    q_std = resolve_q_std({"q_std": np.array([0.25, 0.5])}, targets)
    np.testing.assert_allclose(q_std, [0.25, 0.5])
    with pytest.raises(UncertaintyError, match="Shape q_std"):
        resolve_q_std({"q_std": np.array([0.25])}, targets)


def test_standardized_interval_is_clipped_and_ordered() -> None:
    prediction, lower, upper = standardized_conformal_interval(
        np.array([[0.5, 1.4]]),
        np.array([[1.0, 1.0]]),
        np.array([1.0, 1.0]),
    )
    np.testing.assert_allclose(prediction, [[0.5, 1.4]])
    np.testing.assert_allclose(lower, [[0.0, 0.4]])
    np.testing.assert_allclose(upper, [[1.5, 1.5]])
    assert np.all(lower <= prediction)
    assert np.all(prediction <= upper)
