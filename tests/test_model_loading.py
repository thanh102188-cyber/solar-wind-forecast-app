"""Tests for strict PI-BHTF deployment loading."""

from pathlib import Path
import pytest

torch = pytest.importorskip("torch")
joblib = pytest.importorskip("joblib")

from src.model import PIBHTFNet
from src.model_loader import load_deployment
from src.exceptions import ArtifactCompatibilityError, ArtifactError, ConfigurationError


def _deployment(tmp_path: Path) -> Path:
    source = Path(__file__).parents[1] / "artifacts" / "deployment"
    target = tmp_path / "deployment"
    target.mkdir()
    for filename in ("PI_BHTF.pt", "preprocessing.joblib", "config.json"):
        (target / filename).write_bytes((source / filename).read_bytes())
    return target


def test_missing_checkpoint(tmp_path: Path) -> None:
    deployment = _deployment(tmp_path)
    (deployment / "PI_BHTF.pt").unlink()
    with pytest.raises(ArtifactError, match="Thiếu artifact bắt buộc"):
        load_deployment(deployment, device="cpu")


def test_missing_preprocessing_artifact(tmp_path: Path) -> None:
    deployment = _deployment(tmp_path)
    (deployment / "preprocessing.joblib").unlink()
    with pytest.raises(ArtifactError, match="Thiếu artifact bắt buộc"):
        load_deployment(deployment, device="cpu")


def test_missing_config(tmp_path: Path) -> None:
    deployment = _deployment(tmp_path)
    (deployment / "config.json").unlink()
    with pytest.raises(ArtifactError, match="Thiếu artifact bắt buộc"):
        load_deployment(deployment, device="cpu")


def test_invalid_configuration(tmp_path: Path) -> None:
    deployment = _deployment(tmp_path)
    (deployment / "config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="config.json thiếu trường"):
        load_deployment(deployment, device="cpu")


def test_incompatible_state_dictionary(tmp_path: Path) -> None:
    deployment = _deployment(tmp_path)
    checkpoint = torch.load(deployment / "PI_BHTF.pt", map_location="cpu", weights_only=True)
    checkpoint["state_dict"] = {"not_a_model_parameter": torch.tensor(1.0)}
    torch.save(checkpoint, deployment / "PI_BHTF.pt")
    with pytest.raises(ArtifactCompatibilityError, match="state_dict"):
        load_deployment(deployment, device="cpu")


def test_real_deployment_loads_and_forward_passes() -> None:
    deployment = Path(__file__).parents[1] / "artifacts" / "deployment"
    bundle = load_deployment(deployment, device="cpu")
    assert isinstance(bundle.model, PIBHTFNet)
    assert not bundle.model.training
    input_dim = bundle.checkpoint["input_dim"]
    output_dim = bundle.checkpoint["output_dim"]
    sample = torch.zeros((2, input_dim), dtype=torch.float32)
    mean, logvar = bundle.model(sample)
    assert mean.shape == (2, output_dim)
    assert logvar.shape == (2, output_dim)
    assert torch.all(mean >= 0)
    assert torch.all(mean <= 1.5)
    assert torch.all(logvar >= -7)
    assert torch.all(logvar <= 2.5)
