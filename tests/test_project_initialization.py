"""Smoke tests for the Phase 01 project scaffold."""

from pathlib import Path

from src import config
from src.exceptions import ArtifactError, ForecastAppError


def test_project_paths_are_pathlib_objects() -> None:
    assert isinstance(config.PROJECT_ROOT, Path)
    assert config.MODEL_PATH.parent == config.DEPLOYMENT_DIR


def test_exception_hierarchy() -> None:
    assert issubclass(ArtifactError, ForecastAppError)

