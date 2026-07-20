from __future__ import annotations

from celery import Celery

from api.settings import settings

celery_app = Celery(
    "quant_platform",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
)

celery_app.conf.update(
    task_routes={
        "training.*": {"queue": "training"},
        "backtesting.*": {"queue": "backtesting"},
        "paper_trading.*": {"queue": "paper_trading"},
        "drift.*": {"queue": "drift"},
    },
    task_acks_late=True,
    worker_prefetch_multiplier=1,
    task_time_limit=3600 * 4,
    task_soft_time_limit=3600 * 3.5,
    timezone="UTC",
)

celery_app.conf.beat_schedule = {
    "process-paper-trading-every-minute": {
        "task": "paper_trading.process_active_sessions",
        "schedule": 60.0,
    },
    "check-drift-daily": {
        "task": "drift.check_all_champion_models",
        "schedule": 3600.0 * 24,
    },
}
