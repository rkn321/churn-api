"""Application configuration, driven by environment variables.

All settings can be overridden with ``APP_``-prefixed env vars, e.g.
``APP_DRIFT_PSI_THRESHOLD=0.1``. This keeps the container 12-factor friendly.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# Repo root = two levels up from this file (src/churn_api/config.py -> repo root).
_REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="APP_", env_file=".env", extra="ignore"
    )

    app_name: str = "churn-api"

    # Filesystem layout. Defaults are relative to the repo root so the service
    # behaves the same locally and inside the container (workdir = repo root).
    model_dir: Path = _REPO_ROOT / "models"
    data_dir: Path = _REPO_ROOT / "data"
    log_dir: Path = _REPO_ROOT / "logs"

    model_filename: str = "churn_model.joblib"
    metadata_filename: str = "model_metadata.json"
    reference_filename: str = "reference_sample.csv"

    # Drift detection tuning.
    drift_psi_threshold: float = 0.2  # PSI > 0.2 is the conventional "significant drift" line.
    drift_min_samples: int = 50  # Don't score drift until we have enough live traffic.

    # Protects the retrain endpoint. Override in production (APP_RETRAIN_SECRET).
    retrain_secret: str = "change-me"

    log_level: str = "INFO"

    @property
    def model_path(self) -> Path:
        return self.model_dir / self.model_filename

    @property
    def metadata_path(self) -> Path:
        return self.model_dir / self.metadata_filename

    @property
    def reference_path(self) -> Path:
        return self.model_dir / self.reference_filename

    @property
    def predictions_db_path(self) -> Path:
        return self.log_dir / "predictions.db"


@lru_cache
def get_settings() -> Settings:
    return Settings()
