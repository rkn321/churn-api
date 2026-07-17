"""Shared pytest fixtures.

Each test session gets an isolated temp directory for model artifacts and the
prediction log, a freshly trained (small) model, and reset module singletons so
nothing leaks between the real filesystem and the tests.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

RETRAIN_SECRET = "test-secret"


@pytest.fixture(scope="session")
def trained_env(tmp_path_factory):
    """Point config at temp dirs, train a small model, reset singletons."""
    tmp = tmp_path_factory.mktemp("churn_artifacts")
    import os

    os.environ["APP_MODEL_DIR"] = str(tmp / "models")
    os.environ["APP_LOG_DIR"] = str(tmp / "logs")
    os.environ["APP_RETRAIN_SECRET"] = RETRAIN_SECRET
    os.environ["APP_DRIFT_MIN_SAMPLES"] = "20"

    # Reload config so lru_cache picks up the env, and reset singletons.
    from churn_api import config, model, monitoring

    config.get_settings.cache_clear()
    model._model = None
    monitoring._prediction_log = None

    from churn_api.train import train

    train(seed=1)
    yield


@pytest.fixture
def client(trained_env):
    # Import app after env is configured so its singletons bind to temp dirs.
    # Imported lazily (not reloaded) so the Prometheus metrics register once.
    from churn_api.app import app

    with TestClient(app) as c:
        yield c


@pytest.fixture
def retrain_secret() -> str:
    return RETRAIN_SECRET


@pytest.fixture
def sample_customer() -> dict:
    return {
        "tenure_months": 3.0,
        "monthly_charges": 95.0,
        "total_charges": 285.0,
        "num_support_tickets": 4,
        "age": 29,
        "contract_type": "month-to-month",
        "payment_method": "electronic_check",
        "internet_service": "fiber",
    }
