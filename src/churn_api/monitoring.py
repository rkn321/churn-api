"""Production monitoring: prediction logging + drift detection.

* Every prediction is appended to a SQLite table (inputs, output, latency,
  model version, timestamp). SQLite needs no external service, which suits a
  free-tier deployment.
* Drift is measured with the Population Stability Index (PSI) comparing the
  distribution of recent *live* features against the training reference sample.
  PSI is the industry-standard, model-agnostic drift metric:
      PSI < 0.1  : no significant shift
      0.1–0.2    : moderate shift, worth watching
      PSI > 0.2  : significant shift, investigate / retrain

Note on persistence: on ephemeral free tiers (e.g. Render's default) the SQLite
file is wiped on redeploy/restart. That's fine for a demo; for durable logs
you'd point APP_LOG_DIR at a mounted disk or swap in a managed database.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
from contextlib import contextmanager
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from churn_api.config import Settings, get_settings
from churn_api.data import CATEGORICAL_FEATURES, NUMERIC_FEATURES

logger = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    ts            TEXT    NOT NULL,
    model_version TEXT,
    features      TEXT    NOT NULL,
    prediction    INTEGER NOT NULL,
    probability   REAL    NOT NULL,
    latency_ms    REAL
);
"""


class PredictionLog:
    """Thin SQLite-backed store for logged predictions."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._settings.log_dir.mkdir(parents=True, exist_ok=True)
        self._db_path = str(self._settings.predictions_db_path)
        self._lock = threading.Lock()
        with self._connect() as conn:
            conn.executescript(_SCHEMA)

    @contextmanager
    def _connect(self):
        # check_same_thread=False because FastAPI serves requests across threads.
        conn = sqlite3.connect(self._db_path, check_same_thread=False)
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def log(
        self,
        *,
        features: dict,
        prediction: bool,
        probability: float,
        model_version: str | None,
        latency_ms: float,
    ) -> int:
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO predictions "
                "(ts, model_version, features, prediction, probability, latency_ms) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    datetime.now(UTC).isoformat(),
                    model_version,
                    json.dumps(features),
                    int(prediction),
                    float(probability),
                    float(latency_ms),
                ),
            )
            return int(cur.lastrowid)

    def recent_features(self, limit: int = 1_000) -> pd.DataFrame:
        """Return the most recent logged feature rows as a DataFrame."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT features FROM predictions ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        if not rows:
            return pd.DataFrame()
        return pd.DataFrame([json.loads(r[0]) for r in rows])

    def stats(self) -> dict:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*), AVG(prediction), AVG(latency_ms) FROM predictions"
            ).fetchone()
            latest_version = conn.execute(
                "SELECT model_version FROM predictions ORDER BY id DESC LIMIT 1"
            ).fetchone()
        count, avg_pred, avg_latency = row
        return {
            "total_predictions": int(count or 0),
            "predicted_churn_rate": round(avg_pred, 4) if avg_pred is not None else None,
            "avg_latency_ms": round(avg_latency, 3) if avg_latency is not None else None,
            "model_version": latest_version[0] if latest_version else None,
        }


def _psi_numeric(expected: np.ndarray, actual: np.ndarray, buckets: int = 10) -> float:
    """PSI for a numeric feature using quantile bins from the reference data."""
    quantiles = np.linspace(0, 1, buckets + 1)
    edges = np.unique(np.quantile(expected, quantiles))
    if edges.size < 2:  # constant reference column
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    exp_counts, _ = np.histogram(expected, bins=edges)
    act_counts, _ = np.histogram(actual, bins=edges)
    return _psi_from_counts(exp_counts, act_counts)


def _psi_categorical(expected: pd.Series, actual: pd.Series) -> float:
    categories = expected.astype(str).unique()
    exp_counts = expected.astype(str).value_counts().reindex(categories, fill_value=0)
    act_counts = actual.astype(str).value_counts().reindex(categories, fill_value=0)
    return _psi_from_counts(exp_counts.to_numpy(), act_counts.to_numpy())


def _psi_from_counts(exp_counts: np.ndarray, act_counts: np.ndarray) -> float:
    # Convert to proportions, flooring at a small epsilon to avoid div-by-zero
    # and log(0) when a bin is empty on one side.
    eps = 1e-6
    exp_pct = np.clip(exp_counts / max(exp_counts.sum(), 1), eps, None)
    act_pct = np.clip(act_counts / max(act_counts.sum(), 1), eps, None)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def compute_drift(
    reference: pd.DataFrame,
    live: pd.DataFrame,
    *,
    threshold: float,
) -> list[dict]:
    """Per-feature PSI between the training reference and live traffic."""
    results: list[dict] = []
    for feature in NUMERIC_FEATURES:
        if feature not in live.columns or feature not in reference.columns:
            continue
        psi = _psi_numeric(
            reference[feature].to_numpy(dtype=float),
            pd.to_numeric(live[feature], errors="coerce").dropna().to_numpy(dtype=float),
        )
        results.append({"feature": feature, "psi": round(psi, 4), "drifted": psi > threshold})
    for feature in CATEGORICAL_FEATURES:
        if feature not in live.columns or feature not in reference.columns:
            continue
        psi = _psi_categorical(reference[feature], live[feature])
        results.append({"feature": feature, "psi": round(psi, 4), "drifted": psi > threshold})
    return results


# Module-level singleton.
_prediction_log: PredictionLog | None = None


def get_prediction_log() -> PredictionLog:
    global _prediction_log
    if _prediction_log is None:
        _prediction_log = PredictionLog()
    return _prediction_log
