# syntax=docker/dockerfile:1
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install runtime dependencies first for better layer caching.
COPY requirements.txt ./
RUN pip install -r requirements.txt

# Install the package.
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install -e .

# Bake a trained model into the image so the container is self-contained and
# serves predictions on first boot (no cold-start training needed).
RUN python -m churn_api.train

# Run as a non-root user.
RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

# Render (and most PaaS) inject $PORT; default to 8000 for local runs.
ENV PORT=8000
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import os,urllib.request as u; u.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\",8000)}/health')" || exit 1

CMD ["sh", "-c", "uvicorn churn_api.app:app --host 0.0.0.0 --port ${PORT:-8000}"]
