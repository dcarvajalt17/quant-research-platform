from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql+asyncpg://quant_admin:changeme@localhost:5432/quant_platform"
    redis_url: str = "redis://localhost:6379/0"
    celery_broker_url: str = "redis://localhost:6379/1"
    celery_result_backend: str = "redis://localhost:6379/2"
    mlflow_tracking_uri: str = "http://localhost:5000"

    cors_allowed_origins: str = "http://localhost:80"
    default_max_data_staleness_minutes: int = 15

    secret_key: str = "dev-only-change-me"


settings = Settings()
