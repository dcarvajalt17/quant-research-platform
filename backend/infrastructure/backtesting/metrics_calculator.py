from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class BacktestMetrics:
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


class MetricsCalculator:
    """Cálculo estandarizado de métricas, usado tanto por backtesting como
    por paper trading para que los resultados sean directamente comparables."""

    def __init__(self, risk_free_rate: float = 0.0, periods_per_year: int = 252) -> None:
        self.risk_free_rate = risk_free_rate
        self.periods_per_year = periods_per_year

    def compute(self, trades: pd.DataFrame, equity_series: pd.Series) -> BacktestMetrics:
        if equity_series.empty:
            raise ValueError("equity_series no puede estar vacía")

        returns = equity_series.pct_change().dropna()

        if len(trades) > 0:
            gross_profit = trades.loc[trades["pnl"] > 0, "pnl"].sum()
            gross_loss = abs(trades.loc[trades["pnl"] < 0, "pnl"].sum())
            profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")
            win_rate = (trades["pnl"] > 0).mean() * 100
            avg_win = trades.loc[trades["pnl"] > 0, "pnl"].mean() if (trades["pnl"] > 0).any() else 0.0
            avg_loss = trades.loc[trades["pnl"] < 0, "pnl"].mean() if (trades["pnl"] < 0).any() else 0.0
            win_rate_frac = win_rate / 100
            expectancy = (win_rate_frac * avg_win) + ((1 - win_rate_frac) * avg_loss)
        else:
            profit_factor, win_rate, expectancy = 0.0, 0.0, 0.0

        sharpe = self._sharpe_ratio(returns)
        sortino = self._sortino_ratio(returns)
        max_dd = self._max_drawdown(equity_series)
        cagr = self._cagr(equity_series)
        calmar = cagr / abs(max_dd) if max_dd != 0 else float("inf")

        equity_curve = [{"ts": ts.isoformat(), "equity": float(eq)} for ts, eq in equity_series.items()]

        return BacktestMetrics(
            profit_factor=float(profit_factor),
            sharpe_ratio=float(sharpe),
            sortino_ratio=float(sortino),
            calmar_ratio=float(calmar),
            max_drawdown_pct=float(max_dd),
            cagr_pct=float(cagr),
            win_rate_pct=float(win_rate),
            expectancy=float(expectancy),
            total_trades=len(trades),
            equity_curve=equity_curve,
        )

    def _sharpe_ratio(self, returns: pd.Series) -> float:
        if returns.empty or returns.std() == 0:
            return 0.0
        excess = returns - (self.risk_free_rate / self.periods_per_year)
        return float(np.sqrt(self.periods_per_year) * excess.mean() / returns.std())

    def _sortino_ratio(self, returns: pd.Series) -> float:
        downside = returns[returns < 0]
        if len(downside) == 0 or downside.std() == 0:
            return 0.0
        excess = returns.mean() - (self.risk_free_rate / self.periods_per_year)
        return float(np.sqrt(self.periods_per_year) * excess / downside.std())

    def _max_drawdown(self, equity_series: pd.Series) -> float:
        peak = equity_series.cummax()
        drawdown = (equity_series - peak) / peak
        return float(drawdown.min() * 100)

    def _cagr(self, equity_series: pd.Series) -> float:
        n_periods = len(equity_series)
        years = n_periods / self.periods_per_year
        if years <= 0 or equity_series.iloc[0] <= 0:
            return 0.0
        total_return = equity_series.iloc[-1] / equity_series.iloc[0]
        return float((total_return ** (1 / years) - 1) * 100)
