from uuid import uuid4

import pytest

from core.entities.risk_profile import RiskProfile
from infrastructure.risk_management.risk_engine import RiskEngine


@pytest.fixture
def risk_profile() -> RiskProfile:
    return RiskProfile(
        id=uuid4(),
        name="test",
        stop_loss_pct=2.0,
        take_profit_pct=4.0,
        trailing_stop_pct=1.0,
        max_risk_per_trade_pct=1.0,
        max_daily_risk_pct=3.0,
        max_drawdown_pct=10.0,
        position_sizing_method="fixed",
    )


class TestRiskEngine:
    def test_can_open_position_when_no_limits_breached(self, risk_profile):
        engine = RiskEngine(risk_profile)
        can_open, reason = engine.can_open_position(current_equity=10_000)
        assert can_open is True
        assert reason == "OK"

    def test_cannot_open_position_when_drawdown_limit_reached(self, risk_profile):
        engine = RiskEngine(risk_profile)
        engine.update_state(current_equity=10_000)  # peak
        engine.update_state(current_equity=8_900)  # -11% drawdown, límite es 10%
        can_open, reason = engine.can_open_position(current_equity=8_900)
        assert can_open is False
        assert "Drawdown" in reason

    def test_exit_levels_for_long_position(self, risk_profile):
        engine = RiskEngine(risk_profile)
        levels = engine.calculate_exit_levels(entry_price=100.0, direction="long")
        assert levels.stop_loss_price == pytest.approx(98.0)
        assert levels.take_profit_price == pytest.approx(104.0)

    def test_exit_levels_for_short_position(self, risk_profile):
        engine = RiskEngine(risk_profile)
        levels = engine.calculate_exit_levels(entry_price=100.0, direction="short")
        assert levels.stop_loss_price == pytest.approx(102.0)
        assert levels.take_profit_price == pytest.approx(96.0)

    def test_position_size_respects_max_risk_per_trade(self, risk_profile):
        engine = RiskEngine(risk_profile)
        decision = engine.calculate_position_size(
            capital=10_000, entry_price=100.0, stop_loss_price=98.0
        )
        # riesgo permitido = 1% de 10000 = 100; riesgo por unidad = 2
        assert decision.size == pytest.approx(50.0)

    def test_invalid_direction_raises(self, risk_profile):
        engine = RiskEngine(risk_profile)
        with pytest.raises(ValueError):
            engine.calculate_exit_levels(entry_price=100.0, direction="sideways")
