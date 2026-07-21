from __future__ import annotations

from datetime import datetime, timezone
from uuid import UUID, uuid4

from sqlalchemy import select, update

from core.entities.prediction import Prediction
from core.ports.model_repository import ModelRepositoryPort
from core.value_objects.probability_distribution import ConfidenceInterval, ProbabilityDistribution
from infrastructure.ml_models.base_model import BaseModel
from infrastructure.persistence.database import get_session
from infrastructure.persistence.models.orm_models import ModelVersionORM, PredictionORM


class _ChampionModelRef:
    """Envoltorio que cumple el Protocol ChampionModelRef del dominio,
    respaldado por una fila real de `model_versions` en Postgres."""

    def __init__(self, model_version_id: UUID, feature_set_id: UUID, model: BaseModel):
        self.id = model_version_id
        self.feature_set_id = feature_set_id
        self._model = model

    async def predict_proba(self, features):
        return self._model.predict_proba(features)


class PostgresModelRepository(ModelRepositoryPort):
    """Implementación real de ModelRepositoryPort sobre Postgres.

    Persiste de forma genuina: metadata de modelos (`model_versions`) y
    predicciones (`predictions`) — ambas consultables por SQL, auditable,
    sobreviven a un reinicio del proceso. Lo que aún no persiste en disco
    es el artefacto serializado del modelo entrenado en sí (pesos de
    XGBoost, etc.) — eso se resuelve conectando MLflow (mlflow_run_id ya
    se guarda en la fila, listo para esa integración) y por ahora vive en
    un cache en memoria del proceso, indexado por ese mismo run_id.
    """

    def __init__(self) -> None:
        self._model_cache: dict[str, BaseModel] = {}

    async def register_champion(
        self,
        ticker_id: UUID,
        timeframe: str,
        model_name: str,
        model_type: str,
        feature_set_id: UUID,
        model: BaseModel,
        hyperparameters: dict,
        validation_metrics: dict,
        validation_method: str = "walk_forward",
    ) -> UUID:
        """Registra un nuevo modelo entrenado como campeón: inserta la fila
        de metadata en Postgres, desmarca cualquier campeón previo para
        ese ticker/timeframe, y cachea el artefacto en memoria."""
        mlflow_run_id = f"local-{uuid4()}"
        model_version_id = uuid4()
        now = datetime.now(timezone.utc)

        async with get_session() as session:
            await session.execute(
                update(ModelVersionORM)
                .where(ModelVersionORM.ticker_id == ticker_id)
                .where(ModelVersionORM.timeframe == timeframe)
                .where(ModelVersionORM.is_champion.is_(True))
                .values(is_champion=False)
            )

            session.add(
                ModelVersionORM(
                    id=model_version_id,
                    model_name=model_name,
                    model_type=model_type,
                    ticker_id=ticker_id,
                    timeframe=timeframe,
                    feature_set_id=feature_set_id,
                    mlflow_run_id=mlflow_run_id,
                    hyperparameters=hyperparameters,
                    training_start=now,
                    training_end=now,
                    validation_method=validation_method,
                    validation_metrics=validation_metrics,
                    is_champion=True,
                    status="trained",
                )
            )

        self._model_cache[mlflow_run_id] = model
        return model_version_id

    async def get_champion_model(self, ticker_id: UUID, timeframe: str):
        async with get_session() as session:
            result = await session.execute(
                select(ModelVersionORM)
                .where(ModelVersionORM.ticker_id == ticker_id)
                .where(ModelVersionORM.timeframe == timeframe)
                .where(ModelVersionORM.is_champion.is_(True))
            )
            row = result.scalar_one_or_none()

        if row is None:
            return None

        model = self._model_cache.get(row.mlflow_run_id)
        if model is None:
            # La metadata existe en Postgres pero el artefacto no está en
            # el cache de este proceso (ej. tras un reinicio, o en una
            # réplica distinta de la API). Con MLflow conectado, aquí se
            # cargaría el artefacto real desde el registry en vez de fallar.
            return None

        return _ChampionModelRef(row.id, row.feature_set_id, model)

    async def save_prediction(self, prediction: Prediction) -> None:
        async with get_session() as session:
            session.add(
                PredictionORM(
                    id=prediction.id,
                    model_version_id=prediction.model_version_id,
                    ticker_id=prediction.ticker_id,
                    ts=prediction.ts,
                    horizon=prediction.horizon,
                    prob_up=prediction.distribution.prob_up,
                    prob_down=prediction.distribution.prob_down,
                    prob_sideways=prediction.distribution.prob_sideways,
                    confidence_interval={
                        "lower": prediction.confidence_interval.lower,
                        "upper": prediction.confidence_interval.upper,
                    },
                    shap_values=prediction.shap_top_features,
                )
            )

    async def get_latest_predictions(self, ticker_id: UUID, limit: int = 50) -> list[Prediction]:
        async with get_session() as session:
            result = await session.execute(
                select(PredictionORM)
                .where(PredictionORM.ticker_id == ticker_id)
                .order_by(PredictionORM.ts.desc())
                .limit(limit)
            )
            rows = result.scalars().all()

        predictions = []
        for row in rows:
            prediction = Prediction(
                id=row.id,
                model_version_id=row.model_version_id,
                ticker_id=row.ticker_id,
                ts=row.ts,
                horizon=row.horizon,
                distribution=ProbabilityDistribution(
                    prob_up=float(row.prob_up),
                    prob_down=float(row.prob_down),
                    prob_sideways=float(row.prob_sideways),
                ),
                confidence_interval=ConfidenceInterval(
                    lower=float(row.confidence_interval["lower"]),
                    upper=float(row.confidence_interval["upper"]),
                ),
                shap_top_features=row.shap_values or {},
            )
            predictions.append(prediction)
        return predictions

    async def promote_champion(
        self, ticker_id: UUID, timeframe: str, model_name: str, mlflow_run_id: str
    ) -> None:
        async with get_session() as session:
            await session.execute(
                update(ModelVersionORM)
                .where(ModelVersionORM.ticker_id == ticker_id)
                .where(ModelVersionORM.timeframe == timeframe)
                .values(is_champion=False)
            )
            await session.execute(
                update(ModelVersionORM)
                .where(ModelVersionORM.mlflow_run_id == mlflow_run_id)
                .values(is_champion=True)
            )
