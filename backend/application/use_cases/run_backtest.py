from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from uuid import UUID, uuid4

import pandas as pd

from core.entities.risk_profile import RiskProfile
from core.ports.backtest_engine import BacktestEnginePort
from infrastructure.backtesting.metrics_calculator import BacktestMetrics, MetricsCalculator

BACKTEST_DISCLAIMER = (
    "El rendimiento histórico simulado no garantiza resultados futuros. "
    "Este backtest no considera slippage real, liquidez de mercado, ni "
    "eventos extremos no representados en los datos históricos utilizados."
)


@dataclass
class RunBacktestInput:
    model: object              # instancia BaseModel ya entrenada
    risk_profile: RiskProfile
    ohlcv_df: pd.DataFrame      # datos OHLCV crudos, indexados por timestamp
    feature_df: pd.DataFrame    # features ya calculadas, mismo índice
    initial_capital: float = 10_000.0


@dataclass
class BacktestResult:
    id: UUID
    metrics: BacktestMetrics
    trades: pd.DataFrame
    disclaimer: str = BACKTEST_DISCLAIMER


class RunBacktestUseCase:
    """Orquesta un backtest completo: delega la simulación al motor
    inyectado (BacktestEnginePort, hoy BacktraderEngine) y estandariza
    los resultados con MetricsCalculator, para que sean comparables sin
    importar qué motor los generó.
    """

    def __init__(self, backtest_engine: BacktestEnginePort, metrics_calculator: MetricsCalculator | None = None):
        self._engine = backtest_engine
        self._metrics_calculator = metrics_calculator or MetricsCalculator()

    async def execute(self, input_dto: RunBacktestInput) -> BacktestResult:
        raw_result = await self._engine.run(
            model=input_dto.model,
            risk_profile=input_dto.risk_profile,
            ohlcv_df=input_dto.ohlcv_df,
            feature_df=input_dto.feature_df,
            initial_capital=input_dto.initial_capital,
        )

        trades_df = raw_result["trades"]
        if trades_df is None or trades_df.empty:
            trades_df = pd.DataFrame(columns=["entry_ts", "exit_ts", "direction", "pnl", "exit_reason"])

        equity_curve = raw_result["equity_curve"]
        metrics = self._metrics_calculator.compute(trades_df, equity_curve)

        return BacktestResult(id=uuid4(), metrics=metrics, trades=trades_df)
