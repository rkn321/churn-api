"""FastAPI application: serving + monitoring endpoints.

Endpoints
---------
GET  /                    service metadata
GET  /health              liveness + model status
POST /predict             single churn prediction (logged)
POST /predict/batch       batch predictions (logged)
GET  /metrics             Prometheus exposition format
GET  /monitoring/stats    aggregate stats over logged predictions
GET  /monitoring/drift    PSI drift of live traffic vs training reference
POST /monitoring/retrain  guarded retraining trigger (X-Retrain-Secret header)
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

from churn_api import __version__
from churn_api.config import Settings, get_settings
from churn_api.model import ChurnModel, ModelNotLoadedError, get_model
from churn_api.monitoring import (
    PredictionLog,
    compute_drift,
    get_prediction_log,
)
from churn_api.retrain import run_retrain
from churn_api.schema import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    CustomerFeatures,
    DriftResponse,
    FeatureDrift,
    HealthResponse,
    MonitoringStats,
    PredictionResponse,
    RetrainResponse,
)

logger = logging.getLogger(__name__)

# --- Prometheus metrics ---------------------------------------------------
PREDICTIONS_TOTAL = Counter(
    "churn_predictions_total", "Total churn predictions served", ["outcome"]
)
PREDICTION_LATENCY = Histogram(
    "churn_prediction_latency_seconds", "Model inference latency in seconds"
)
DRIFT_PSI = Gauge(
    "churn_feature_psi", "Latest PSI value per feature from drift checks", ["feature"]
)
MODEL_INFO = Gauge(
    "churn_model_info", "Deployed model info (value is always 1)", ["model_version"]
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    model = get_model()
    if not model.is_loaded:
        logger.warning("Starting without a loaded model — call /monitoring/retrain "
                       "or run `python -m churn_api.train`.")
    elif model.version:
        MODEL_INFO.labels(model_version=model.version).set(1)
    # Ensure the prediction log / DB is initialised at startup.
    get_prediction_log()
    yield


app = FastAPI(
    title="Churn Prediction API",
    version=__version__,
    description=(
        "A deployed ML service that predicts customer churn, logs every "
        "prediction, monitors feature drift (PSI), and supports retraining."
    ),
    lifespan=lifespan,
)


# --- Dependencies ---------------------------------------------------------
def _model_dep() -> ChurnModel:
    return get_model()


def _log_dep() -> PredictionLog:
    return get_prediction_log()


def _settings_dep() -> Settings:
    return get_settings()


def _predict_and_log(
    customer: CustomerFeatures,
    model: ChurnModel,
    log: PredictionLog,
) -> PredictionResponse:
    features = customer.model_dump()
    start = time.perf_counter()
    try:
        churn, proba = model.predict_one(features)
    except ModelNotLoadedError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    latency_ms = (time.perf_counter() - start) * 1000

    PREDICTION_LATENCY.observe(latency_ms / 1000)
    PREDICTIONS_TOTAL.labels(outcome="churn" if churn else "retain").inc()

    prediction_id = log.log(
        features=features,
        prediction=churn,
        probability=proba,
        model_version=model.version,
        latency_ms=latency_ms,
    )
    return PredictionResponse(
        churn=churn,
        churn_probability=round(proba, 6),
        model_version=model.version or "unknown",
        prediction_id=prediction_id,
    )


# --- Routes ---------------------------------------------------------------
@app.get("/")
def root() -> dict:
    return {
        "service": "churn-api",
        "version": __version__,
        "docs": "/docs",
        "endpoints": [
            "/health",
            "/predict",
            "/predict/batch",
            "/metrics",
            "/monitoring/stats",
            "/monitoring/drift",
            "/monitoring/retrain",
        ],
    }


@app.get("/health", response_model=HealthResponse)
def health(model: ChurnModel = Depends(_model_dep)) -> HealthResponse:
    return HealthResponse(
        status="ok" if model.is_loaded else "degraded",
        model_loaded=model.is_loaded,
        model_version=model.version,
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(
    customer: CustomerFeatures,
    model: ChurnModel = Depends(_model_dep),
    log: PredictionLog = Depends(_log_dep),
) -> PredictionResponse:
    return _predict_and_log(customer, model, log)


@app.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(
    request: BatchPredictionRequest,
    model: ChurnModel = Depends(_model_dep),
    log: PredictionLog = Depends(_log_dep),
) -> BatchPredictionResponse:
    predictions = [_predict_and_log(c, model, log) for c in request.customers]
    return BatchPredictionResponse(predictions=predictions)


@app.get("/metrics")
def metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/monitoring/stats", response_model=MonitoringStats)
def monitoring_stats(log: PredictionLog = Depends(_log_dep)) -> MonitoringStats:
    return MonitoringStats(**log.stats())


@app.get("/monitoring/drift", response_model=DriftResponse)
def monitoring_drift(
    log: PredictionLog = Depends(_log_dep),
    settings: Settings = Depends(_settings_dep),
) -> DriftResponse:
    live = log.recent_features(limit=1_000)
    threshold = settings.drift_psi_threshold
    n = len(live)

    if n < settings.drift_min_samples:
        return DriftResponse(
            drift_detected=False,
            samples_evaluated=n,
            threshold=threshold,
            features=[],
            recommendation=(
                f"Need at least {settings.drift_min_samples} logged predictions "
                f"to assess drift (have {n})."
            ),
        )

    if not settings.reference_path.exists():
        raise HTTPException(
            status_code=503,
            detail="No reference sample found; train the model first.",
        )
    reference = pd.read_csv(settings.reference_path)

    feature_drift = compute_drift(reference, live, threshold=threshold)
    for fd in feature_drift:
        DRIFT_PSI.labels(feature=fd["feature"]).set(fd["psi"])

    drifted = [fd["feature"] for fd in feature_drift if fd["drifted"]]
    drift_detected = bool(drifted)
    recommendation = (
        f"Drift detected in: {', '.join(drifted)}. Consider retraining."
        if drift_detected
        else "No significant drift. Model is operating within expected distributions."
    )
    return DriftResponse(
        drift_detected=drift_detected,
        samples_evaluated=n,
        threshold=threshold,
        features=[FeatureDrift(**fd) for fd in feature_drift],
        recommendation=recommendation,
    )


@app.post("/monitoring/retrain", response_model=RetrainResponse)
def monitoring_retrain(
    x_retrain_secret: str = Header(..., alias="X-Retrain-Secret"),
    settings: Settings = Depends(_settings_dep),
) -> RetrainResponse:
    if x_retrain_secret != settings.retrain_secret:
        raise HTTPException(status_code=403, detail="Invalid retrain secret.")

    result = run_retrain()

    # Refresh Prometheus model_info gauge to the new version.
    MODEL_INFO.clear()
    MODEL_INFO.labels(model_version=result["new_version"]).set(1)

    return RetrainResponse(**result)
