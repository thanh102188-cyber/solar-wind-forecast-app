"""Application-specific exceptions."""


class ForecastAppError(Exception):
    """Base exception for expected application errors."""


class ConfigurationError(ForecastAppError):
    """Raised when application configuration is invalid or incomplete."""


class ArtifactError(ForecastAppError):
    """Raised when a required deployment artifact is unavailable."""


class ArtifactCompatibilityError(ArtifactError):
    """Raised when an artifact does not match the model contract."""

