from uuid import uuid4

import pytest

from core.entities.risk_profile import RiskProfile
from core.exceptions.domain_exceptions import InvalidRiskConfigurationError


def _make_profile(**overrides) -> RiskProfile:
    defaults = dict(
        id=uuid4(),
        name="conservador",
        stop_loss_pct=2.0,
        take_profit_pct=4.0,
        trailing_stop_pct=None,
        max_risk_per_trade_pct=1.0,
        max_daily_risk_pct=3.0,
        max_drawdown_pct=15.0,
        position_sizing_method="fixed",
    )
    defaults.update(overrides)
    return RiskProfile(**defaults)


class TestRiskProfile:
    def test_valid_profile_is_created(self):
        profile = _make_profile()
        assert profile.max_risk_per_trade_pct == 1.0

    def test_risk_per_trade_cannot_exceed_daily_risk(self):
        with pytest.raises(InvalidRiskConfigurationError, match="riesgo diario"):
            _make_profile(max_risk_per_trade_pct=5.0, max_daily_risk_pct=3.0)

    def test_invalid_sizing_method_rejected(self):
        with pytest.raises(InvalidRiskConfigurationError, match="sizing"):
            _make_profile(position_sizing_method="martingale")

    def test_drawdown_out_of_range_rejected(self):
        with pytest.raises(InvalidRiskConfigurationError, match="max_drawdown_pct"):
            _make_profile(max_drawdown_pct=150.0)

    def test_fixed_sizing_uses_risk_amount_directly(self):
        profile = _make_profile(max_risk_per_trade_pct=2.0)
        size = profile.calculate_position_size(capital=10_000)
        assert size == 200.0

    def test_volatility_based_requires_volatility(self):
        profile = _make_profile(position_sizing_method="volatility_based")
        with pytest.raises(InvalidRiskConfigurationError, match="volatilidad"):
            profile.calculate_position_size(capital=10_000)

    def test_volatility_based_scales_inversely_with_volatility(self):
        profile = _make_profile(position_sizing_method="volatility_based", max_risk_per_trade_pct=1.0)
        low_vol_size = profile.calculate_position_size(capital=10_000, volatility=0.5)
        high_vol_size = profile.calculate_position_size(capital=10_000, volatility=2.0)
        assert low_vol_size > high_vol_size
