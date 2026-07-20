"""Value objects relacionados con distribuciones de probabilidad de escenarios.

Regla de negocio central del sistema: NINGÚN resultado de modelo puede
expresarse como señal binaria. Todo pasa por ProbabilityDistribution.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ProbabilityDistribution:
    """Representa siempre una distribución de probabilidad sobre los tres
    escenarios posibles de mercado: subida, bajada, lateralidad.
    """

    prob_up: float
    prob_down: float
    prob_sideways: float

    def __post_init__(self) -> None:
        total = self.prob_up + self.prob_down + self.prob_sideways
        if not (0.99 <= total <= 1.01):
            raise ValueError(f"Las probabilidades deben sumar 1.0, suman {total}")
        for name, value in (
            ("prob_up", self.prob_up),
            ("prob_down", self.prob_down),
            ("prob_sideways", self.prob_sideways),
        ):
            if not (0.0 <= value <= 1.0):
                raise ValueError(f"{name} debe estar entre 0 y 1, es {value}")

    @property
    def dominant_scenario(self) -> str:
        """Escenario con mayor probabilidad. Es descriptivo, NUNCA una señal de trading."""
        candidates = [
            ("up", self.prob_up),
            ("down", self.prob_down),
            ("sideways", self.prob_sideways),
        ]
        return max(candidates, key=lambda item: item[1])[0]

    @property
    def is_low_confidence(self) -> bool:
        """True si el escenario dominante no se separa claramente del resto."""
        probs = sorted([self.prob_up, self.prob_down, self.prob_sideways], reverse=True)
        return (probs[0] - probs[1]) < 0.10

    def as_dict(self) -> dict[str, float]:
        return {
            "prob_up": self.prob_up,
            "prob_down": self.prob_down,
            "prob_sideways": self.prob_sideways,
        }


@dataclass(frozen=True)
class ConfidenceInterval:
    """Intervalo de confianza asociado a una predicción, obtenido vía bootstrap."""

    lower: float
    upper: float
    level: float = 0.95

    def __post_init__(self) -> None:
        if self.lower > self.upper:
            raise ValueError("El límite inferior no puede ser mayor al superior")
        if not (0.0 < self.level <= 1.0):
            raise ValueError("El nivel de confianza debe estar entre 0 y 1")
