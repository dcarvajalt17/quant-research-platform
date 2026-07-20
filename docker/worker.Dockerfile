FROM python:3.13-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

COPY backend/pyproject.toml ./
RUN pip install --no-cache-dir \
    fastapi pydantic pydantic-settings sqlalchemy asyncpg alembic \
    redis celery pandas numpy scikit-learn xgboost lightgbm catboost optuna mlflow shap \
    statsmodels scipy python-dotenv

# Dependencias pesadas de Deep Learning solo aquí, no en la imagen de la API
COPY backend/requirements-ml.txt .
RUN pip install --no-cache-dir -r requirements-ml.txt

COPY backend/ .
COPY ml_workers/ ./ml_workers/

CMD ["celery", "-A", "infrastructure.messaging.celery_app", "worker", \
     "--loglevel=info", "--concurrency=2"]
