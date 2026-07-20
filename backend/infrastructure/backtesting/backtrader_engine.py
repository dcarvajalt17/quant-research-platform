from __future__ import annotations

from typing import Any

import backtrader as bt
import pandas as pd

from core.entities.risk_profile import RiskProfile
from core.ports.backtest_engine import BacktestEnginePort
from infrastructure.backtesting.probabilistic_strategy import ProbabilisticStrategy
from infrastructure.risk_management.risk_engine import RiskEngine


class BacktraderEngine(BacktestEnginePort):
    """Motor de backtesting basado en eventos (Backtrader). Se usa para el
    backtest "oficial" que se reporta al usuario, porque simula operación
    por operación con la misma lógica de riesgo que luego usará paper
    trading — a diferencia de VectorBT (vectorizado, más rápido, pensado
    para barridos masivos de parámetros de riesgo, no implementado aún
    en este esqueleto).
    """

    def __init__(self, commission_rate: float = 0.0005, min_confidence_threshold: float = 0.10) -> None:
        self.commission_rate = commission_rate
        self.min_confidence_threshold = min_confidence_threshold

    async def run(
        self,
        model: Any,
        risk_profile: RiskProfile,
        ohlcv_df: pd.DataFrame,
        feature_df: pd.DataFrame,
        initial_capital: float,
    ) -> dict:
        if len(ohlcv_df) < 10:
            raise ValueError("Se requieren al menos 10 barras para correr un backtest")

        # Backtrader opera internamente con datetimes tz-naive; se normaliza
        # el índice aquí para evitar errores de comparación tz-aware/naive
        # dentro de la estrategia (ver ProbabilisticStrategy._get_features_at).
        ohlcv_naive = ohlcv_df.copy()
        ohlcv_naive.index = ohlcv_naive.index.tz_localize(None) if ohlcv_naive.index.tz is not None else ohlcv_naive.index

        feature_df_naive = feature_df.copy()
        feature_df_naive.index = (
            feature_df_naive.index.tz_localize(None) if feature_df_naive.index.tz is not None else feature_df_naive.index
        )

        cerebro = bt.Cerebro(stdstats=False)
        cerebro.broker.setcash(initial_capital)
        cerebro.broker.setcommission(commission=self.commission_rate)

        data_feed = bt.feeds.PandasData(dataname=ohlcv_naive)
        cerebro.adddata(data_feed)

        risk_engine = RiskEngine(risk_profile)
        cerebro.addstrategy(
            ProbabilisticStrategy,
            model=model,
            risk_engine=risk_engine,
            feature_window=feature_df_naive,
            min_confidence_threshold=self.min_confidence_threshold,
            commission_rate=self.commission_rate,
        )

        cerebro.addanalyzer(bt.analyzers.TimeReturn, _name="time_return", timeframe=bt.TimeFrame.NoTimeFrame)

        results = cerebro.run()
        strategy_result = results[0]

        equity_curve = self._build_equity_curve(strategy_result, ohlcv_naive, initial_capital)
        trades_df = pd.DataFrame(strategy_result.trades_log)

        return {
            "final_equity": cerebro.broker.getvalue(),
            "trades": trades_df,
            "equity_curve": equity_curve,
        }

    @staticmethod
    def _build_equity_curve(strategy_result, ohlcv_df: pd.DataFrame, initial_capital: float) -> pd.Series:
        """Reconstruye la curva de equity barra a barra a partir del PnL
        acumulado de los trades cerrados. Es una aproximación simplificada
        (no marca a mercado posiciones abiertas entre barras), suficiente
        para el propósito educativo/de investigación de este esqueleto."""
        equity = pd.Series(initial_capital, index=ohlcv_df.index, dtype=float)
        cumulative_pnl = 0.0
        for trade in strategy_result.trades_log:
            cumulative_pnl += trade["pnl"]
            mask = equity.index >= pd.Timestamp(trade["exit_ts"])
            equity.loc[mask] = initial_capital + cumulative_pnl
        return equity
