from __future__ import annotations

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, Field

PREDICTION_DISCLAIMER = (
    "Estimación estadística basada en datos históricos. "
    "No constituye asesoría financiera ni garantía de resultados."
)


class PredictionRequestSchema(BaseModel):
    ticker_symbol: str = Field(..., examples=["EURUSD"])
    timeframe: str = Field(..., examples=["1h", "1d"])
    horizon: str = Field(..., examples=["1d", "5d"])
    use_real_data: bool = Field(
        default=False,
        description=(
            "Si es true, entrena y predice sobre datos de mercado reales "
            "(vía yfinance) en vez de datos sintéticos de demostración. "
            "Requiere que el backend tenga acceso a internet."
        ),
    )


class PredictionResponseSchema(BaseModel):
    prediction_id: UUID
    ticker_symbol: str
    generated_at: datetime
    scenario_dominant: str
    prob_up: float
    prob_down: float
    prob_sideways: float
    low_confidence_warning: bool
    confidence_interval: dict[str, float]
    top_contributing_features: dict[str, float]
    disclaimer: str = PREDICTION_DISCLAIMER

    model_config = {
        "json_schema_extra": {
            "example": {
                "scenario_dominant": "up",
                "prob_up": 0.42,
                "prob_down": 0.31,
                "prob_sideways": 0.27,
                "low_confidence_warning": True,
                "confidence_interval": {"lower": 0.35, "upper": 0.49},
            }
        }
    }
