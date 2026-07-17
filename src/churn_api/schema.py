"""Pydantic request/response models — the API contract.

These validate incoming JSON, generate the OpenAPI docs, and give clients typed
errors instead of 500s when they send garbage.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

ContractType = Literal["month-to-month", "one-year", "two-year"]
PaymentMethod = Literal["credit_card", "bank_transfer", "electronic_check"]
InternetService = Literal["dsl", "fiber", "none"]


class CustomerFeatures(BaseModel):
    """A single customer's features for a churn prediction."""

    tenure_months: float = Field(..., ge=0, le=120, examples=[5.0])
    monthly_charges: float = Field(..., ge=0, le=1000, examples=[89.5])
    total_charges: float = Field(..., ge=0, examples=[450.0])
    num_support_tickets: int = Field(..., ge=0, le=100, examples=[3])
    age: int = Field(..., ge=18, le=120, examples=[34])
    contract_type: ContractType = Field(..., examples=["month-to-month"])
    payment_method: PaymentMethod = Field(..., examples=["electronic_check"])
    internet_service: InternetService = Field(..., examples=["fiber"])


class PredictionResponse(BaseModel):
    churn: bool = Field(..., description="True if the customer is predicted to churn.")
    churn_probability: float = Field(..., ge=0, le=1)
    model_version: str
    prediction_id: int = Field(..., description="Row id in the prediction log.")


class BatchPredictionRequest(BaseModel):
    customers: list[CustomerFeatures] = Field(..., min_length=1, max_length=1000)


class BatchPredictionResponse(BaseModel):
    predictions: list[PredictionResponse]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_version: str | None = None


class FeatureDrift(BaseModel):
    feature: str
    psi: float
    drifted: bool


class DriftResponse(BaseModel):
    drift_detected: bool
    samples_evaluated: int
    threshold: float
    features: list[FeatureDrift]
    recommendation: str


class MonitoringStats(BaseModel):
    total_predictions: int
    predicted_churn_rate: float | None
    avg_latency_ms: float | None
    model_version: str | None


class RetrainResponse(BaseModel):
    status: str
    previous_version: str | None
    new_version: str
    metrics: dict[str, float]
