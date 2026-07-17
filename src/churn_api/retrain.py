"""Retraining trigger.

In a real system a retrain is kicked off by a scheduler or a drift alert and
runs as a separate job. Here we expose it as a guarded endpoint (see app.py)
that retrains synchronously and hot-swaps the in-memory model, which is enough
to demonstrate the closed monitoring -> retrain -> redeploy loop.
"""

from __future__ import annotations

import logging

from churn_api.config import get_settings
from churn_api.model import get_model
from churn_api.train import train

logger = logging.getLogger(__name__)


def run_retrain(*, seed: int = 7, drift: float = 0.0) -> dict:
    """Retrain the model, reload it into memory, and return the outcome.

    A fresh seed (and optional drift) simulates retraining on newly collected
    data. Returns previous/new versions and the new model's metrics.
    """
    settings = get_settings()
    model = get_model()
    previous_version = model.version

    logger.info("Retraining triggered (previous version=%s)", previous_version)
    result = train(settings, seed=seed, drift=drift)

    # Hot-swap: reload the freshly written artifact into the live singleton.
    model.load()

    return {
        "status": "retrained",
        "previous_version": previous_version,
        "new_version": result["model_version"],
        "metrics": {
            k: v for k, v in result.items() if k != "model_version"
        },
    }
