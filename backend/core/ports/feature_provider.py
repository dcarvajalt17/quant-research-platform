from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime
from uuid import UUID

import pandas as pd


class FeatureProviderPort(ABC):
    """Contrato para obtener las features más recientes de un ticker,
    sin que la capa de aplicación conozca de dónde vienen (Redis cache,
    Postgres, o cálculo en caliente)."""

    @abstractmethod
    async def get_latest_features(
        self, ticker_id: UUID, timeframe: str, feature_set_id: UUID
    ) -> tuple[pd.DataFrame, datetime]:
        """Retorna (dataframe_de_features, timestamp_de_la_ultima_barra_usada)."""
        ...


class MarketDataProviderPort(ABC):
    """Contrato para proveedores externos de datos de mercado (Alpha Vantage,
    Yahoo Finance, etc.). Cada adapter concreto implementa esta interfaz."""

    @abstractmethod
    async def fetch_ohlcv(
        self, symbol: str, timeframe: str, start: datetime, end: datetime
    ) -> pd.DataFrame:
        ...

    @abstractmethod
    async def fetch_economic_calendar(self, start: datetime, end: datetime) -> pd.DataFrame:
        ...
