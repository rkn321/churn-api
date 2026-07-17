"""Training pipeline.

Run as a module::

    python -m churn_api.train

Produces three artifacts in ``models/``:
  * ``churn_model.joblib``    — the fitted sklearn Pipeline (preprocessing + model)
  * ``model_metadata.json``   — model card: version, metrics, feature schema, timestamp
  * ``reference_sample.csv``  — a sample of training features used as the drift baseline
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime

import joblib
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churn_api.config import Settings, get_settings
from churn_api.data import (
    CATEGORICAL_FEATURES,
    FEATURES,
    NUMERIC_FEATURES,
    TARGET,
    generate_customers,
)

logger = logging.getLogger(__name__)

REFERENCE_SAMPLE_SIZE = 1_000


def build_pipeline() -> Pipeline:
    """Preprocessing + classifier as a single serializable object."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
        ]
    )
    model = HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.08,
        max_depth=6,
        random_state=42,
    )
    return Pipeline([("preprocess", preprocessor), ("model", model)])


def make_version() -> str:
    """Human-readable, sortable version tied to training time."""
    from churn_api import __version__

    ts = datetime.now(UTC).strftime("%Y%m%d%H%M%S%f")
    return f"{__version__}+{ts}"


def train(settings: Settings | None = None, *, seed: int = 42, drift: float = 0.0) -> dict:
    """Train, evaluate, and persist the model. Returns the metrics dict."""
    settings = settings or get_settings()
    settings.model_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Generating training data (seed=%s, drift=%s)", seed, drift)
    df = generate_customers(n=8_000, seed=seed, drift=drift)

    X = df[FEATURES]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y
    )

    pipeline = build_pipeline()
    logger.info("Fitting pipeline on %d rows", len(X_train))
    pipeline.fit(X_train, y_train)

    proba = pipeline.predict_proba(X_test)[:, 1]
    preds = (proba >= 0.5).astype(int)
    metrics = {
        "accuracy": round(float(accuracy_score(y_test, preds)), 4),
        "f1": round(float(f1_score(y_test, preds)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
        "test_size": int(len(y_test)),
        "train_churn_rate": round(float(y_train.mean()), 4),
    }
    logger.info("Evaluation metrics: %s", metrics)

    version = make_version()
    metadata = {
        "model_version": version,
        "trained_at": datetime.now(UTC).isoformat(),
        "algorithm": "HistGradientBoostingClassifier",
        "features": {
            "numeric": NUMERIC_FEATURES,
            "categorical": CATEGORICAL_FEATURES,
        },
        "metrics": metrics,
        "training_seed": seed,
        "training_drift": drift,
    }

    # Persist artifacts.
    joblib.dump(pipeline, settings.model_path)
    settings.metadata_path.write_text(json.dumps(metadata, indent=2))

    # Drift baseline: a sample of the training feature distributions.
    reference = X_train.sample(
        n=min(REFERENCE_SAMPLE_SIZE, len(X_train)), random_state=seed
    )
    reference.to_csv(settings.reference_path, index=False)

    logger.info("Saved model %s to %s", version, settings.model_path)
    return {**metrics, "model_version": version}


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    result = train()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
