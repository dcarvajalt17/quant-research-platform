from uuid import uuid4

import pandas as pd
import pytest

from application.use_cases.run_backtest import RunBacktestInput, RunBacktestUseCase
from core.entities.risk_profile import RiskProfile
from core.ports.backtest_engine import BacktestEnginePort


class StubBacktestEngine(BacktestEnginePort):
    """Motor de backtesting falso: devuelve resultados fijos para poder
    probar RunBacktestUseCase de forma aislada, sin correr Backtrader
    ni entrenar ningún modelo real."""

    def __init__(self, trades: list[dict], equity_values: list[float]):
        self._trades = trades
        self._equity_values = equity_values

    async def run(self, model, risk_profile, ohlcv_df, feature_df, initial_capital):
        dates = pd.date_range("2024-01-01", periods=len(self._equity_values), freq="D")
        equity_curve = pd.Series(self._equity_values, index=dates)
        trades_df = pd.DataFrame(self._trades)
        return {"final_equity": self._equity_values[-1], "trades": trades_df, "equity_curve": equity_curve}


def _make_risk_profile() -> RiskProfile:
    return RiskProfile(
        id=uuid4(),
        name="test",
        stop_loss_pct=2.0,
        take_profit_pct=4.0,
        trailing_stop_pct=None,
        max_risk_per_trade_pct=1.0,
        max_daily_risk_pct=5.0,
        max_drawdown_pct=20.0,
        position_sizing_method="fixed",
    )


@pytest.mark.asyncio
class TestRunBacktestUseCase:
    async def test_execute_returns_metrics_and_disclaimer(self):
        trades = [
            {"entry_ts": "2024-01-01", "exit_ts": "2024-01-02", "direction": "long", "pnl": 100, "exit_reason": "take_profit"},
            {"entry_ts": "2024-01-02", "exit_ts": "2024-01-03", "direction": "short", "pnl": -50, "exit_reason": "stop_loss"},
        ]
        engine = StubBacktestEngine(trades, [10_000, 10_100, 10_050])
        use_case = RunBacktestUseCase(engine)

        result = await use_case.execute(
            RunBacktestInput(
                model=object(),
                risk_profile=_make_risk_profile(),
                ohlcv_df=pd.DataFrame({"close": [1, 2, 3]}),
                feature_df=pd.DataFrame({"f1": [1, 2, 3]}),
                initial_capital=10_000,
            )
        )

        assert result.metrics.total_trades == 2
        assert "no garantiza resultados futuros" in result.disclaimer

    async def test_execute_handles_zero_trades_gracefully(self):
        engine = StubBacktestEngine([], [10_000, 10_000, 10_000])
        use_case = RunBacktestUseCase(engine)

        result = await use_case.execute(
            RunBacktestInput(
                model=object(),
                risk_profile=_make_risk_profile(),
                ohlcv_df=pd.DataFrame({"close": [1, 2, 3]}),
                feature_df=pd.DataFrame({"f1": [1, 2, 3]}),
                initial_capital=10_000,
            )
        )

        assert result.metrics.total_trades == 0
        assert result.metrics.win_rate_pct == 0.0
