from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Protocol
from uuid import UUID

from core.entities.prediction import Prediction


class ChampionModelRef(Protocol):
    """Contrato mínimo que debe cumplir la referencia a un modelo campeón
    devuelta por el repositorio, sin acoplar el dominio a una librería de ML."""

    id: UUID
    feature_set_id: UUID

    async def predict_proba(self, features): ...


class ModelRepositoryPort(ABC):
    @abstractmethod
    async def get_champion_model(self, ticker_id: UUID, timeframe: str) -> ChampionModelRef | None:
        ...

    @abstractmethod
    async def save_prediction(self, prediction: Prediction) -> None:
        ...

    @abstractmethod
    async def get_latest_predictions(self, ticker_id: UUID, limit: int = 50) -> list[Prediction]:
        ...

    @abstractmethod
    async def promote_champion(
        self, ticker_id: UUID, timeframe: str, model_name: str, mlflow_run_id: str
    ) -> None:
        ...
