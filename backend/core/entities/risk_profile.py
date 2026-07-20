from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

from core.exceptions.domain_exceptions import InvalidRiskConfigurationError

VALID_SIZING_METHODS = {"fixed", "kelly", "volatility_based"}


@dataclass
class RiskProfile:
    """Configuración de gestión de riesgo. Se valida a sí misma al construirse,
    para que un perfil inconsistente nunca pueda llegar al motor de riesgo."""

    id: UUID
    name: str
    stop_loss_pct: float | None
    take_profit_pct: float | None
    trailing_stop_pct: float | None
    max_risk_per_trade_pct: float
    max_daily_risk_pct: float
    max_drawdown_pct: float
    position_sizing_method: str

    def __post_init__(self) -> None:
        if self.position_sizing_method not in VALID_SIZING_METHODS:
            raise InvalidRiskConfigurationError(
                f"Método de sizing desconocido: {self.position_sizing_method}"
            )
        if self.max_risk_per_trade_pct <= 0:
            raise InvalidRiskConfigurationError("max_risk_per_trade_pct debe ser positivo")
        if self.max_risk_per_trade_pct > self.max_daily_risk_pct:
            raise InvalidRiskConfigurationError(
                "El riesgo máximo por operación no puede superar el riesgo diario máximo"
            )
        if not (0 < self.max_drawdown_pct <= 100):
            raise InvalidRiskConfigurationError("max_drawdown_pct debe estar entre 0 y 100")

    def calculate_position_size(self, capital: float, volatility: float | None = None) -> float:
        risk_amount = capital * (self.max_risk_per_trade_pct / 100)
        if self.position_sizing_method == "fixed":
            return risk_amount
        if self.position_sizing_method == "volatility_based":
            if not volatility:
                raise InvalidRiskConfigurationError(
                    "volatility_based requiere un valor de volatilidad válido"
                )
            return risk_amount / volatility
        raise NotImplementedError(
            "kelly requiere win_rate/payoff_ratio históricos; se calcula en el use case"
        )
