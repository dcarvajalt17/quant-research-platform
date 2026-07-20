from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from uuid import UUID, uuid4

from core.entities.prediction import Prediction
from core.exceptions.domain_exceptions import ModelNotReadyError, StaleDataError
from core.ports.feature_provider import FeatureProviderPort
from core.ports.model_repository import ModelRepositoryPort
from core.value_objects.probability_distribution import ConfidenceInterval, ProbabilityDistribution


@dataclass
class GeneratePredictionInput:
    ticker_id: UUID
    timeframe: str
    horizon: str


class GeneratePredictionUseCase:
    """Orquesta la generación de una predicción probabilística.

    No conoce XGBoost, LSTM ni ninguna librería de ML directamente: delega
    en el modelo campeón registrado, accedido a través de los ports. Aplica
    dos reglas éticas no negociables: no predice sin modelo validado
    (ModelNotReadyError) y no predice con datos desactualizados (StaleDataError).
    """

    def __init__(
        self,
        model_repository: ModelRepositoryPort,
        feature_provider: FeatureProviderPort,
        max_data_staleness_minutes: int = 15,
    ) -> None:
        self._model_repository = model_repository
        self._feature_provider = feature_provider
        self._max_staleness = max_data_staleness_minutes

    async def execute(self, input_dto: GeneratePredictionInput) -> Prediction:
        champion = await self._model_repository.get_champion_model(
            input_dto.ticker_id, input_dto.timeframe
        )
        if champion is None:
            raise ModelNotReadyError(
                f"No hay modelo campeón activo para {input_dto.ticker_id}/{input_dto.timeframe}"
            )

        features, feature_ts = await self._feature_provider.get_latest_features(
            input_dto.ticker_id, input_dto.timeframe, champion.feature_set_id
        )

        staleness_minutes = (datetime.now(timezone.utc) - feature_ts).total_seconds() / 60
        if staleness_minutes > self._max_staleness:
            raise StaleDataError(
                f"Los datos tienen {staleness_minutes:.1f} min de antigüedad, "
                f"máximo permitido {self._max_staleness} min"
            )

        raw_output = await champion.predict_proba(features)

        distribution = ProbabilityDistribution(
            prob_up=raw_output.prob_up,
            prob_down=raw_output.prob_down,
            prob_sideways=raw_output.prob_sideways,
        )
        confidence_interval = ConfidenceInterval(lower=raw_output.ci_lower, upper=raw_output.ci_upper)

        prediction = Prediction(
            id=uuid4(),
            model_version_id=champion.id,
            ticker_id=input_dto.ticker_id,
            ts=datetime.now(timezone.utc),
            horizon=input_dto.horizon,
            distribution=distribution,
            confidence_interval=confidence_interval,
            shap_top_features=raw_output.shap_top_features,
        )

        await self._model_repository.save_prediction(prediction)
        return prediction
