"""Unit tests for drift detection and prediction logging."""

from __future__ import annotations

import numpy as np

from churn_api.data import generate_customers
from churn_api.monitoring import _psi_numeric, compute_drift


def test_psi_is_near_zero_for_identical_distributions():
    rng = np.random.default_rng(0)
    x = rng.normal(size=2000)
    assert _psi_numeric(x, x) < 0.01


def test_psi_grows_with_a_shifted_distribution():
    rng = np.random.default_rng(0)
    base = rng.normal(0, 1, size=2000)
    shifted = rng.normal(3, 1, size=2000)  # clear mean shift
    assert _psi_numeric(base, shifted) > 0.2


def test_compute_drift_flags_drifted_population():
    reference = generate_customers(n=1500, seed=1, drift=0.0)
    drifted_live = generate_customers(n=1500, seed=2, drift=1.5)

    results = compute_drift(reference, drifted_live, threshold=0.2)
    drifted_features = {r["feature"] for r in results if r["drifted"]}

    # A strongly drifted population should trip PSI on at least one feature.
    assert drifted_features
    # monthly_charges mean is explicitly shifted by the drift parameter.
    assert "monthly_charges" in drifted_features


def test_compute_drift_quiet_for_same_distribution():
    reference = generate_customers(n=1500, seed=1, drift=0.0)
    live = generate_customers(n=1500, seed=99, drift=0.0)

    results = compute_drift(reference, live, threshold=0.2)
    assert not any(r["drifted"] for r in results)


def test_drift_endpoint_needs_minimum_samples(client, sample_customer):
    # Fresh log has < APP_DRIFT_MIN_SAMPLES rows.
    resp = client.get("/monitoring/drift")
    assert resp.status_code == 200
    body = resp.json()
    assert body["drift_detected"] is False
    assert "at least" in body["recommendation"]
