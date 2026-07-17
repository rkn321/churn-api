.PHONY: install train test lint format run docker-build docker-run load-test clean

install:  ## Install dev dependencies + package (editable)
	pip install -r requirements-dev.txt
	pip install -e .

train:  ## Train the model and write artifacts to models/
	python -m churn_api.train

test:  ## Run the test suite
	pytest

lint:  ## Lint with ruff
	ruff check .

format:  ## Auto-format + fix with ruff
	ruff format .
	ruff check --fix .

run:  ## Run the API locally with autoreload
	uvicorn churn_api.app:app --reload --port 8000

docker-build:  ## Build the Docker image
	docker build -t churn-api:local .

docker-run:  ## Run the container locally on :8000
	docker run --rm -p 8000:8000 -e APP_RETRAIN_SECRET=local-secret churn-api:local

load-test:  ## Send simulated (optionally drifted) traffic to a running API
	python scripts/generate_load.py --n 300 --drift 1.5

clean:  ## Remove generated artifacts and caches
	rm -rf models data logs .pytest_cache .ruff_cache **/__pycache__
