from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Numeric,
    String,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class TickerORM(Base):
    __tablename__ = "tickers"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    symbol: Mapped[str] = mapped_column(String(20), unique=True, nullable=False)
    name: Mapped[str | None] = mapped_column(String(200))
    asset_class: Mapped[str] = mapped_column(String(30), nullable=False)
    exchange: Mapped[str | None] = mapped_column(String(50))
    timezone: Mapped[str] = mapped_column(String(50), nullable=False, default="UTC")
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=datetime.utcnow)


class FeatureSetORM(Base):
    __tablename__ = "feature_sets"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(100), nullable=False)
    version: Mapped[str] = mapped_column(String(20), nullable=False)
    feature_list: Mapped[dict] = mapped_column(JSONB, nullable=False)
    transformation_code_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=datetime.utcnow)


class ModelVersionORM(Base):
    __tablename__ = "model_versions"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    model_name: Mapped[str] = mapped_column(String(100), nullable=False)
    model_type: Mapped[str] = mapped_column(String(30), nullable=False)
    ticker_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("tickers.id"))
    timeframe: Mapped[str] = mapped_column(String(10), nullable=False)
    feature_set_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("feature_sets.id"))
    mlflow_run_id: Mapped[str] = mapped_column(String(100), nullable=False, unique=True)
    hyperparameters: Mapped[dict] = mapped_column(JSONB, nullable=False)
    training_start: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    training_end: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    validation_method: Mapped[str] = mapped_column(String(30), nullable=False)
    validation_metrics: Mapped[dict] = mapped_column(JSONB, nullable=False)
    overfitting_flag: Mapped[bool] = mapped_column(Boolean, default=False)
    is_champion: Mapped[bool] = mapped_column(Boolean, default=False)
    status: Mapped[str] = mapped_column(String(20), default="trained")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=datetime.utcnow)


class PredictionORM(Base):
    __tablename__ = "predictions"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    model_version_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("model_versions.id"))
    ticker_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("tickers.id"), primary_key=False)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), primary_key=True)
    horizon: Mapped[str] = mapped_column(String(10), nullable=False)
    prob_up: Mapped[float] = mapped_column(Numeric(5, 4), nullable=False)
    prob_down: Mapped[float] = mapped_column(Numeric(5, 4), nullable=False)
    prob_sideways: Mapped[float] = mapped_column(Numeric(5, 4), nullable=False)
    confidence_interval: Mapped[dict] = mapped_column(JSONB, nullable=False)
    shap_values: Mapped[dict | None] = mapped_column(JSONB)

    __table_args__ = (
        CheckConstraint("prob_up BETWEEN 0 AND 1", name="prob_up_range"),
        CheckConstraint("prob_down BETWEEN 0 AND 1", name="prob_down_range"),
        CheckConstraint("prob_sideways BETWEEN 0 AND 1", name="prob_sideways_range"),
    )


class RiskProfileORM(Base):
    __tablename__ = "risk_profiles"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(100), nullable=False)
    stop_loss_pct: Mapped[float | None] = mapped_column(Numeric(6, 4))
    take_profit_pct: Mapped[float | None] = mapped_column(Numeric(6, 4))
    trailing_stop_pct: Mapped[float | None] = mapped_column(Numeric(6, 4))
    max_risk_per_trade_pct: Mapped[float] = mapped_column(Numeric(6, 4), nullable=False)
    max_daily_risk_pct: Mapped[float] = mapped_column(Numeric(6, 4), nullable=False)
    max_drawdown_pct: Mapped[float] = mapped_column(Numeric(6, 4), nullable=False)
    position_sizing_method: Mapped[str] = mapped_column(String(30), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=datetime.utcnow)


class BacktestRunORM(Base):
    __tablename__ = "backtest_runs"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    model_version_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("model_versions.id"))
    risk_profile_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("risk_profiles.id"))
    ticker_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("tickers.id"))
    engine: Mapped[str] = mapped_column(String(30), nullable=False)
    period_start: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    period_end: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    initial_capital: Mapped[float] = mapped_column(Numeric(18, 2), nullable=False)
    status: Mapped[str] = mapped_column(String(20), default="running")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=datetime.utcnow)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class BacktestMetricsORM(Base):
    __tablename__ = "backtest_metrics"

    backtest_run_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("backtest_runs.id"), primary_key=True
    )
    profit_factor: Mapped[float | None] = mapped_column(Numeric(10, 4))
    sharpe_ratio: Mapped[float | None] = mapped_column(Numeric(10, 4))
    sortino_ratio: Mapped[float | None] = mapped_column(Numeric(10, 4))
    calmar_ratio: Mapped[float | None] = mapped_column(Numeric(10, 4))
    max_drawdown_pct: Mapped[float | None] = mapped_column(Numeric(6, 4))
    cagr_pct: Mapped[float | None] = mapped_column(Numeric(6, 4))
    win_rate_pct: Mapped[float | None] = mapped_column(Numeric(6, 4))
    expectancy: Mapped[float | None] = mapped_column(Numeric(18, 6))
    total_trades: Mapped[int | None]
    equity_curve: Mapped[dict | None] = mapped_column(JSONB)
