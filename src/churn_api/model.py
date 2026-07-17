"""Model loading and inference wrapper.

Holds the fitted pipeline + metadata in memory and exposes a small, typed
prediction API. Reloadable so the retrain endpoint can hot-swap the model
without restarting the process.
"""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path

import joblib
import pandas as pd

from churn_api.config import Settings, get_settings
from churn_api.data import FEATURES

logger = logging.getLogger(__name__)


class ModelNotLoadedError(RuntimeError):
    """Raised when a prediction is requested but no model artifact is available."""


class ChurnModel:
    """Thread-safe holder for the fitted pipeline and its metadata."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._lock = threading.RLock()
        self._pipeline = None
        self._metadata: dict = {}

    def load(self) -> bool:
        """Load artifacts from disk if present. Returns True on success."""
        with self._lock:
            model_path: Path = self._settings.model_path
            if not model_path.exists():
                logger.warning("Model artifact not found at %s", model_path)
                return False
            self._pipeline = joblib.load(model_path)
            if self._settings.metadata_path.exists():
                self._metadata = json.loads(self._settings.metadata_path.read_text())
            logger.info("Loaded model version %s", self.version)
            return True

    @property
    def is_loaded(self) -> bool:
        return self._pipeline is not None

    @property
    def version(self) -> str | None:
        return self._metadata.get("model_version")

    @property
    def metadata(self) -> dict:
        return dict(self._metadata)

    def predict_one(self, features: dict) -> tuple[bool, float]:
        """Return (churn, churn_probability) for a single customer dict."""
        churn, proba = self.predict_many([features])
        return churn[0], proba[0]

    def predict_many(self, rows: list[dict]) -> tuple[list[bool], list[float]]:
        with self._lock:
            if self._pipeline is None:
                raise ModelNotLoadedError("Model is not loaded; train it first.")
            # Column order matters for the ColumnTransformer.
            frame = pd.DataFrame(rows)[FEATURES]
            proba = self._pipeline.predict_proba(frame)[:, 1]
        churn = [bool(p >= 0.5) for p in proba]
        return churn, [float(p) for p in proba]


# Module-level singleton used by the FastAPI app.
_model: ChurnModel | None = None


def get_model() -> ChurnModel:
    global _model
    if _model is None:
        _model = ChurnModel()
        _model.load()
    return _model
