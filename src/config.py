"""Central application paths and runtime configuration.

Paths are resolved relative to the project root so the application can run
from different working directories without machine-specific configuration.
"""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
DEPLOYMENT_DIR = ARTIFACTS_DIR / "deployment"
ASSETS_DIR = PROJECT_ROOT / "assets"
DOCS_DIR = PROJECT_ROOT / "docs"

MODEL_PATH = DEPLOYMENT_DIR / "PI_BHTF.pt"
PREPROCESSING_PATH = DEPLOYMENT_DIR / "preprocessing.joblib"
DEPLOYMENT_CONFIG_PATH = DEPLOYMENT_DIR / "config.json"
STYLES_PATH = ASSETS_DIR / "styles.css"

APP_TITLE = "Dự báo năng lượng Solar + Wind"

