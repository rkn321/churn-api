"""Synthetic customer-churn dataset generator.

The data is intentionally synthetic so the whole project is reproducible with no
external downloads. Features are named and interrelated the way a real churn
dataset would be (short-tenure month-to-month customers on electronic-check
billing churn more), and the generator can inject distribution *drift* so the
monitoring layer has something realistic to detect.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

NUMERIC_FEATURES = [
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "num_support_tickets",
    "age",
]
CATEGORICAL_FEATURES = [
    "contract_type",
    "payment_method",
    "internet_service",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "churned"

CONTRACT_TYPES = ["month-to-month", "one-year", "two-year"]
PAYMENT_METHODS = ["credit_card", "bank_transfer", "electronic_check"]
INTERNET_SERVICES = ["dsl", "fiber", "none"]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate_customers(
    n: int = 5_000,
    *,
    seed: int = 42,
    drift: float = 0.0,
) -> pd.DataFrame:
    """Generate a synthetic churn dataset.

    Parameters
    ----------
    n:
        Number of rows.
    seed:
        RNG seed for reproducibility.
    drift:
        0.0 produces the "reference" population. Increasing it (e.g. 1.0)
        shifts the population — higher charges, more fiber, more month-to-month
        contracts, more churn — simulating the world changing under a deployed
        model. Used to demo drift detection and retraining.
    """
    rng = np.random.default_rng(seed)

    # --- numeric features -------------------------------------------------
    tenure = rng.gamma(shape=2.0, scale=12.0, size=n).clip(0, 72)
    tenure = np.maximum(0, tenure - drift * 8)  # drift: newer, shorter-tenure base

    monthly = rng.normal(70 + drift * 15, 30, size=n).clip(15, 200)
    total = (monthly * np.maximum(tenure, 1) * rng.uniform(0.85, 1.15, size=n)).round(2)
    tickets = rng.poisson(1.5 + drift * 1.0, size=n).clip(0, 20)
    age = rng.normal(45 - drift * 5, 15, size=n).clip(18, 95).round().astype(int)

    # --- categorical features (drift shifts the mix) ----------------------
    contract = rng.choice(
        CONTRACT_TYPES,
        size=n,
        p=_normalize([0.55 + 0.15 * drift, 0.25 - 0.075 * drift, 0.20 - 0.075 * drift]),
    )
    payment = rng.choice(
        PAYMENT_METHODS,
        size=n,
        p=_normalize([0.35 - 0.1 * drift, 0.30 - 0.05 * drift, 0.35 + 0.15 * drift]),
    )
    internet = rng.choice(
        INTERNET_SERVICES,
        size=n,
        p=_normalize([0.35 - 0.1 * drift, 0.45 + 0.15 * drift, 0.20 - 0.05 * drift]),
    )

    df = pd.DataFrame(
        {
            "tenure_months": tenure.round(1),
            "monthly_charges": monthly.round(2),
            "total_charges": total,
            "num_support_tickets": tickets,
            "age": age,
            "contract_type": contract,
            "payment_method": payment,
            "internet_service": internet,
        }
    )

    # --- target: churn probability as a function of the features ----------
    logit = (
        -1.0
        - 0.045 * df["tenure_months"]
        + 0.012 * df["monthly_charges"]
        + 0.18 * df["num_support_tickets"]
        + np.where(df["contract_type"] == "month-to-month", 1.1, 0.0)
        + np.where(df["contract_type"] == "two-year", -0.8, 0.0)
        + np.where(df["payment_method"] == "electronic_check", 0.6, 0.0)
        + np.where(df["internet_service"] == "fiber", 0.4, 0.0)
        - 0.01 * (df["age"] - 45)
    )
    prob = _sigmoid(logit.to_numpy())
    df[TARGET] = (rng.uniform(size=n) < prob).astype(int)
    return df


def _normalize(weights: list[float]) -> list[float]:
    arr = np.clip(np.array(weights, dtype=float), 1e-6, None)
    return (arr / arr.sum()).tolist()
