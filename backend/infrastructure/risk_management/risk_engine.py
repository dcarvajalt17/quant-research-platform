from __future__ import annotations

from dataclasses import dataclass

from core.entities.risk_profile import RiskProfile


@dataclass
class PositionSizeDecision:
    size: float
    risk_amount: float
    reason: str


@dataclass
class ExitLevels:
    stop_loss_price: float | None
    take_profit_price: float | None
    trailing_stop_distance: float | None


class RiskEngine:
    """Punto único de verdad para todas las decisiones de riesgo. Se inyecta
    tanto en el motor de backtesting como en paper trading, para garantizar
    comportamiento idéntico entre ambos y hacer sus resultados comparables.
    """

    def __init__(self, risk_profile: RiskProfile) -> None:
        self.profile = risk_profile
        self._daily_risk_used: float = 0.0
        self._current_drawdown_pct: float = 0.0
        self._peak_equity: float | None = None

    def can_open_position(self, current_equity: float) -> tuple[bool, str]:
        if self._current_drawdown_pct >= self.profile.max_drawdown_pct:
            return False, f"Drawdown máximo alcanzado ({self._current_drawdown_pct:.2f}%)"
        if self._daily_risk_used >= self.profile.max_daily_risk_pct:
            return False, f"Riesgo diario máximo alcanzado ({self._daily_risk_used:.2f}%)"
        return True, "OK"

    def calculate_position_size(
        self,
        capital: float,
        entry_price: float,
        stop_loss_price: float,
        volatility: float | None = None,
    ) -> PositionSizeDecision:
        risk_per_unit = abs(entry_price - stop_loss_price)
        if risk_per_unit == 0:
            raise ValueError("El stop loss no puede ser igual al precio de entrada")

        risk_amount = capital * (self.profile.max_risk_per_trade_pct / 100)

        if self.profile.position_sizing_method == "volatility_based" and volatility:
            adjusted_risk = risk_amount / max(volatility, 1e-6)
            size = adjusted_risk / risk_per_unit
            reason = "volatility_adjusted"
        else:
            size = risk_amount / risk_per_unit
            reason = "fixed_fractional"

        return PositionSizeDecision(size=size, risk_amount=risk_amount, reason=reason)

    def calculate_exit_levels(self, entry_price: float, direction: str) -> ExitLevels:
        if direction not in ("long", "short"):
            raise ValueError("direction debe ser 'long' o 'short'")
        sign = 1 if direction == "long" else -1

        stop_loss = (
            entry_price * (1 - sign * self.profile.stop_loss_pct / 100)
            if self.profile.stop_loss_pct
            else None
        )
        take_profit = (
            entry_price * (1 + sign * self.profile.take_profit_pct / 100)
            if self.profile.take_profit_pct
            else None
        )
        trailing_distance = (
            entry_price * (self.profile.trailing_stop_pct / 100)
            if self.profile.trailing_stop_pct
            else None
        )

        return ExitLevels(
            stop_loss_price=stop_loss,
            take_profit_price=take_profit,
            trailing_stop_distance=trailing_distance,
        )

    def update_state(self, current_equity: float, trade_pnl_pct: float | None = None) -> None:
        if self._peak_equity is None or current_equity > self._peak_equity:
            self._peak_equity = current_equity

        self._current_drawdown_pct = (
            (self._peak_equity - current_equity) / self._peak_equity * 100 if self._peak_equity else 0.0
        )

        if trade_pnl_pct is not None and trade_pnl_pct < 0:
            self._daily_risk_used += abs(trade_pnl_pct)

    def reset_daily_risk(self) -> None:
        self._daily_risk_used = 0.0

    @property
    def current_drawdown_pct(self) -> float:
        return self._current_drawdown_pct

    @property
    def daily_risk_used_pct(self) -> float:
        return self._daily_risk_used
