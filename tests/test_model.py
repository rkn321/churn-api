"""Tests for the training pipeline and model wrapper."""

from __future__ import annotations

from churn_api.data import FEATURES, TARGET, generate_customers
from churn_api.train import build_pipeline


def test_generate_customers_is_reproducible():
    a = generate_customers(n=500, seed=123)
    b = generate_customers(n=500, seed=123)
    assert a.equals(b)


def test_generated_data_has_expected_columns():
    df = generate_customers(n=100, seed=1)
    for col in FEATURES + [TARGET]:
        assert col in df.columns
    assert set(df[TARGET].unique()).issubset({0, 1})


def test_pipeline_trains_and_beats_baseline():
    df = generate_customers(n=3000, seed=1)
    split = 2400
    train_df, test_df = df.iloc[:split], df.iloc[split:]

    pipeline = build_pipeline()
    pipeline.fit(train_df[FEATURES], train_df[TARGET])

    acc = pipeline.score(test_df[FEATURES], test_df[TARGET])
    majority_baseline = max(
        test_df[TARGET].mean(), 1 - test_df[TARGET].mean()
    )
    assert acc >= majority_baseline  # model should be at least as good as guessing majority


def test_drift_parameter_shifts_churn_rate():
    baseline = generate_customers(n=4000, seed=1, drift=0.0)[TARGET].mean()
    drifted = generate_customers(n=4000, seed=1, drift=1.5)[TARGET].mean()
    assert drifted > baseline  # drift makes the population churn more
