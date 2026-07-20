import pandas as pd
import pytest

from infrastructure.backtesting.metrics_calculator import MetricsCalculator


def _make_equity_series(values: list[float]) -> pd.Series:
    dates = pd.date_range("2024-01-01", periods=len(values), freq="D")
    return pd.Series(values, index=dates)


def _make_trades(pnls: list[float]) -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=len(pnls), freq="D")
    return pd.DataFrame(
        {
            "entry_ts": dates,
            "exit_ts": dates,
            "direction": ["long"] * len(pnls),
            "pnl": pnls,
            "exit_reason": ["take_profit"] * len(pnls),
        }
    )


class TestMetricsCalculator:
    def test_profit_factor_with_wins_and_losses(self):
        calc = MetricsCalculator()
        trades = _make_trades([100, -50, 200, -100])
        equity = _make_equity_series([10_000, 10_100, 10_050, 10_250, 10_150])

        metrics = calc.compute(trades, equity)
        # gross_profit=300, gross_loss=150 -> profit_factor=2.0
        assert metrics.profit_factor == pytest.approx(2.0)
        assert metrics.total_trades == 4

    def test_profit_factor_is_infinite_with_no_losses(self):
        calc = MetricsCalculator()
        trades = _make_trades([100, 50])
        equity = _make_equity_series([10_000, 10_100, 10_150])

        metrics = calc.compute(trades, equity)
        assert metrics.profit_factor == float("inf")

    def test_win_rate_computed_correctly(self):
        calc = MetricsCalculator()
        trades = _make_trades([100, -50, 100, 100])
        equity = _make_equity_series([10_000, 10_100, 10_050, 10_150, 10_250])

        metrics = calc.compute(trades, equity)
        assert metrics.win_rate_pct == pytest.approx(75.0)

    def test_no_trades_returns_zeroed_trade_metrics(self):
        calc = MetricsCalculator()
        trades = pd.DataFrame(columns=["entry_ts", "exit_ts", "direction", "pnl", "exit_reason"])
        equity = _make_equity_series([10_000, 10_050, 10_100])

        metrics = calc.compute(trades, equity)
        assert metrics.total_trades == 0
        assert metrics.win_rate_pct == 0.0
        assert metrics.expectancy == 0.0

    def test_max_drawdown_is_negative_when_equity_declines(self):
        calc = MetricsCalculator()
        trades = _make_trades([0])
        equity = _make_equity_series([10_000, 11_000, 9_000, 9_500])

        metrics = calc.compute(trades, equity)
        # drawdown desde el pico de 11000 hasta 9000 = -18.18%
        assert metrics.max_drawdown_pct == pytest.approx(-18.1818, abs=1e-2)

    def test_equity_curve_serialized_correctly(self):
        calc = MetricsCalculator()
        trades = _make_trades([50])
        equity = _make_equity_series([10_000, 10_050])

        metrics = calc.compute(trades, equity)
        assert len(metrics.equity_curve) == 2
        assert metrics.equity_curve[0]["equity"] == 10_000
        assert "ts" in metrics.equity_curve[0]

    def test_empty_equity_series_raises(self):
        calc = MetricsCalculator()
        trades = _make_trades([])
        with pytest.raises(ValueError, match="no puede estar vacía"):
            calc.compute(trades, pd.Series(dtype=float))
