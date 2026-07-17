"""API-level tests via FastAPI's TestClient."""

from __future__ import annotations


def test_health_ok(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_version"]


def test_predict_returns_valid_response(client, sample_customer):
    resp = client.post("/predict", json=sample_customer)
    assert resp.status_code == 200
    body = resp.json()
    assert isinstance(body["churn"], bool)
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["prediction_id"] >= 1
    assert body["model_version"]


def test_high_risk_customer_scores_higher_than_low_risk(client, sample_customer):
    low_risk = {
        **sample_customer,
        "tenure_months": 60.0,
        "num_support_tickets": 0,
        "contract_type": "two-year",
        "payment_method": "credit_card",
        "internet_service": "dsl",
    }
    high = client.post("/predict", json=sample_customer).json()["churn_probability"]
    low = client.post("/predict", json=low_risk).json()["churn_probability"]
    assert high > low


def test_predict_validation_error(client, sample_customer):
    bad = {**sample_customer, "contract_type": "lifetime"}  # not an allowed literal
    resp = client.post("/predict", json=bad)
    assert resp.status_code == 422


def test_predict_batch(client, sample_customer):
    resp = client.post("/predict/batch", json={"customers": [sample_customer] * 3})
    assert resp.status_code == 200
    assert len(resp.json()["predictions"]) == 3


def test_metrics_endpoint_exposes_prometheus(client, sample_customer):
    client.post("/predict", json=sample_customer)
    resp = client.get("/metrics")
    assert resp.status_code == 200
    assert "churn_predictions_total" in resp.text


def test_stats_reflect_logged_predictions(client, sample_customer):
    client.post("/predict", json=sample_customer)
    resp = client.get("/monitoring/stats")
    assert resp.status_code == 200
    assert resp.json()["total_predictions"] >= 1


def test_retrain_requires_secret(client):
    assert client.post("/monitoring/retrain").status_code == 422  # missing header
    bad = client.post("/monitoring/retrain", headers={"X-Retrain-Secret": "nope"})
    assert bad.status_code == 403


def test_retrain_swaps_model_version(client, retrain_secret):
    before = client.get("/health").json()["model_version"]
    resp = client.post("/monitoring/retrain", headers={"X-Retrain-Secret": retrain_secret})
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "retrained"
    assert body["new_version"] != before
    assert client.get("/health").json()["model_version"] == body["new_version"]
