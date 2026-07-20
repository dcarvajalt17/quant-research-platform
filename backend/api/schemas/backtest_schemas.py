from __future__ import annotations

from pydantic import BaseModel, Field

BACKTEST_DISCLAIMER = (
    "El rendimiento histórico simulado no garantiza resultados futuros. "
    "No considera slippage real ni eventos extremos no representados en los datos."
)


class RiskProfileSchema(BaseModel):
    stop_loss_pct: float | None = Field(default=2.0)
    take_profit_pct: float | None = Field(default=4.0)
    trailing_stop_pct: float | None = Field(default=None)
    max_risk_per_trade_pct: float = Field(default=1.0)
    max_daily_risk_pct: float = Field(default=5.0)
    max_drawdown_pct: float = Field(default=20.0)
    position_sizing_method: str = Field(default="fixed")


class BacktestRequestSchema(BaseModel):
    ticker_symbol: str = Field(..., examples=["EURUSD"])
    timeframe: str = Field(..., examples=["1h"])
    lookback_days: int = Field(default=90, ge=10, le=730)
    initial_capital: float = Field(default=10_000.0, gt=0)
    min_confidence_threshold: float = Field(default=0.10, ge=0.0, le=1.0)
    risk_profile: RiskProfileSchema = Field(default_factory=RiskProfileSchema)
    use_real_data: bool = Field(default=False)


class BacktestMetricsSchema(BaseModel):
    profit_factor: float
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    max_drawdown_pct: float
    cagr_pct: float
    win_rate_pct: float
    expectancy: float
    total_trades: int
    equity_curve: list[dict]


class BacktestResponseSchema(BaseModel):
    backtest_id: str
    ticker_symbol: str
    metrics: BacktestMetricsSchema
    disclaimer: str = BACKTEST_DISCLAIMER
