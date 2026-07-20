from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from uuid import UUID

from core.value_objects.probability_distribution import ConfidenceInterval, ProbabilityDistribution

DISCLAIMER_TEXT = (
    "Esta predicción es una estimación estadística basada en datos históricos. "
    "No constituye asesoría financiera ni garantiza resultados futuros. "
    "Los mercados financieros son inherentemente inciertos."
)


@dataclass
class Prediction:
    """Registro inmutable de una predicción generada por un modelo campeón.
    Nunca se sobrescribe: es un hecho histórico de "qué dijo el modelo en su momento".
    """

    id: UUID
    model_version_id: UUID
    ticker_id: UUID
    ts: datetime
    horizon: str
    distribution: ProbabilityDistribution
    confidence_interval: ConfidenceInterval
    shap_top_features: dict[str, float] = field(default_factory=dict)
    disclaimer: str = field(default=DISCLAIMER_TEXT, init=False)

    def to_summary(self) -> dict:
        """Representación segura para exponer al usuario final vía API."""
        return {
            "scenario_dominant": self.distribution.dominant_scenario,
            "prob_up": self.distribution.prob_up,
            "prob_down": self.distribution.prob_down,
            "prob_sideways": self.distribution.prob_sideways,
            "low_confidence_warning": self.distribution.is_low_confidence,
            "confidence_interval": {
                "lower": self.confidence_interval.lower,
                "upper": self.confidence_interval.upper,
            },
            "disclaimer": self.disclaimer,
        }
