# Churn Prediction API — a deployed ML service with monitoring

A production-shaped machine-learning service: a customer-churn model served
behind a **FastAPI** API, containerized with **Docker**, tested and built in
**CI**, and deployable to a free tier (**Render**). The point of this project is
not the model — it's everything *around* the model that turns a notebook into a
running system:

- **Prediction logging** — every request is persisted (inputs, output, latency, model version)
- **Drift detection** — PSI (Population Stability Index) compares live traffic to the training distribution
- **Retraining trigger** — a guarded endpoint that retrains and hot-swaps the model
- **Observability** — a Prometheus `/metrics` endpoint and JSON monitoring stats

> The dataset is **synthetic** (generated in [`data.py`](src/churn_api/data.py)) so the
> whole project is reproducible with zero downloads. The generator models
> realistic relationships (short-tenure, month-to-month, electronic-check
> customers churn more) and can inject distribution *drift* to exercise the
> monitoring layer.

---

## Architecture

```
                       ┌─────────────────────────────────────────┐
   client ──POST /predict──▶  FastAPI app (app.py)               │
                       │        │                                 │
                       │        ├─▶ ChurnModel (model.py)  ── joblib pipeline
                       │        │      (StandardScaler + OneHot + HistGBoost)
                       │        │                                 │
                       │        ├─▶ PredictionLog (SQLite) ──▶ logs/predictions.db
                       │        │                                 │
                       │        └─▶ Prometheus metrics ──▶ GET /metrics
                       │                                          │
   GET /monitoring/drift ─▶ PSI(reference vs recent live) ──▶ drift report
   POST /monitoring/retrain ─▶ train.py ─▶ new artifact ─▶ hot-swap in memory
                       └─────────────────────────────────────────┘
```

## Endpoints

| Method | Path                    | Purpose                                             |
|--------|-------------------------|-----------------------------------------------------|
| GET    | `/`                     | Service metadata + endpoint index                   |
| GET    | `/health`               | Liveness + whether a model is loaded + version      |
| POST   | `/predict`              | Single prediction (logged)                          |
| POST   | `/predict/batch`        | Batch predictions (logged)                          |
| GET    | `/metrics`              | Prometheus exposition (counts, latency, PSI, model) |
| GET    | `/monitoring/stats`     | Aggregate stats over logged predictions             |
| GET    | `/monitoring/drift`     | Per-feature PSI vs training reference               |
| POST   | `/monitoring/retrain`   | Retrain + hot-swap (needs `X-Retrain-Secret`)       |
| GET    | `/docs`                 | Interactive OpenAPI (Swagger) UI                    |

## Quickstart (local)

```bash
# 1. Install (Python 3.11+)
python -m venv .venv && source .venv/Scripts/activate   # Windows Git Bash
#                                   source .venv/bin/activate  (macOS/Linux)
pip install -r requirements-dev.txt && pip install -e .

# 2. Train the model (writes models/churn_model.joblib + metadata + reference)
python -m churn_api.train

# 3. Run the API
uvicorn churn_api.app:app --reload --port 8000
# open http://localhost:8000/docs
```

Make one prediction:

```bash
curl -X POST http://localhost:8000/predict -H 'Content-Type: application/json' -d '{
  "tenure_months": 3, "monthly_charges": 95, "total_charges": 285,
  "num_support_tickets": 4, "age": 29, "contract_type": "month-to-month",
  "payment_method": "electronic_check", "internet_service": "fiber"
}'
# → {"churn":true,"churn_probability":0.99,"model_version":"0.1.0+...","prediction_id":1}
```

## Demo: the monitoring → retrain loop

This is the part that shows "thinking about models in production." With the API
running:

```bash
# Send 200 requests from a DRIFTED population (world has shifted under the model)
python scripts/generate_load.py --n 200 --drift 1.5

curl http://localhost:8000/monitoring/stats
#   {"total_predictions":200,"predicted_churn_rate":0.88,"avg_latency_ms":6.5,...}

curl http://localhost:8000/monitoring/drift
#   {"drift_detected":true,"threshold":0.2,
#    "features":[{"feature":"tenure_months","psi":0.84,"drifted":true}, ...],
#    "recommendation":"Drift detected in: ... Consider retraining."}

# Act on the recommendation — retrain and hot-swap the live model
curl -X POST http://localhost:8000/monitoring/retrain -H "X-Retrain-Secret: change-me"
#   {"status":"retrained","previous_version":"...","new_version":"...","metrics":{...}}
```

Run `generate_load.py` **without** `--drift` and the drift report stays quiet —
PSI on every feature sits below the 0.2 threshold.

### How drift is measured (PSI)

For each feature we bin the training reference distribution and compare the
proportion of live traffic falling in each bin:

```
PSI = Σ (live% − ref%) · ln(live% / ref%)
```

Conventional reading: **< 0.1** stable, **0.1–0.2** moderate shift, **> 0.2**
significant drift. Numeric features use quantile bins; categoricals use category
frequencies. See [`monitoring.py`](src/churn_api/monitoring.py).

## Docker

```bash
docker build -t churn-api:local .
docker run --rm -p 8000:8000 -e APP_RETRAIN_SECRET=local-secret churn-api:local
```

The image **trains the model at build time**, so the container serves
predictions immediately on boot — no cold-start training.

## Deploy to Render (free tier)

This repo ships a [`render.yaml`](render.yaml) Blueprint.

1. Push the repo to GitHub.
2. In Render: **New → Blueprint**, select the repo. Render reads `render.yaml`,
   builds the Dockerfile, and deploys a free web service.
3. `APP_RETRAIN_SECRET` is auto-generated by Render; `healthCheckPath` is
   `/health`. Render injects `$PORT`, which the container binds to.
4. Visit `https://<your-service>.onrender.com/docs`.

> **Free-tier caveats (by design, documented honestly):** the filesystem is
> ephemeral, so the SQLite prediction log resets on redeploy/restart, and free
> services sleep after inactivity (first request cold-starts). For durable logs,
> mount a Render disk at `APP_LOG_DIR` or swap SQLite for a managed database;
> the storage layer is isolated in `monitoring.py` for exactly that reason.

## CI

[`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs on every push/PR:

1. **Lint** with ruff
2. **Train** the model (smoke-tests the training pipeline)
3. **Test** with pytest
4. **Build** the Docker image and **smoke-test the container** (health + a live prediction)

## Configuration

All settings are environment variables with the `APP_` prefix (see
[`.env.example`](.env.example) and [`config.py`](src/churn_api/config.py)):

| Variable                   | Default     | Meaning                                   |
|----------------------------|-------------|-------------------------------------------|
| `APP_RETRAIN_SECRET`       | `change-me` | Secret for `POST /monitoring/retrain`     |
| `APP_DRIFT_PSI_THRESHOLD`  | `0.2`       | PSI above which a feature is "drifted"     |
| `APP_DRIFT_MIN_SAMPLES`    | `50`        | Min logged predictions before scoring drift |
| `APP_LOG_LEVEL`            | `INFO`      | Log verbosity                             |

## Project structure

```
src/churn_api/
  config.py       env-driven settings (pydantic-settings)
  data.py         synthetic churn generator (+ drift injection)
  schema.py       pydantic request/response models (the API contract)
  train.py        training pipeline → model + model card + drift reference
  model.py        thread-safe, reloadable model wrapper
  monitoring.py   SQLite prediction log + PSI drift detection
  retrain.py      retrain + hot-swap logic
  app.py          FastAPI app: serving + monitoring + Prometheus metrics
tests/            API, model, and monitoring tests (pytest + TestClient)
scripts/          load generator for demos
Dockerfile        self-contained image (trains at build)
render.yaml       Render Blueprint
.github/workflows/ci.yml   lint + train + test + docker build/smoke
```

## Tests

```bash
pytest            # 18 tests: API contract, model quality, drift math
ruff check .      # lint
```

## Possible extensions

- Persist logs to Postgres and add a Grafana dashboard over `/metrics`
- Ground-truth feedback endpoint → real accuracy/precision tracking over time
- Scheduled drift check that auto-opens a retraining job (GitHub Action / cron)
- Model registry + A/B or shadow deployment of a candidate model

## License

MIT — see [LICENSE](LICENSE).
