from __future__ import annotations

from datetime import datetime, timezone
from uuid import UUID, uuid4

import numpy as np
import pandas as pd

from core.entities.prediction import Prediction
from core.ports.feature_provider import FeatureProviderPort
from core.ports.model_repository import ModelRepositoryPort
from infrastructure.feature_engineering.technical_indicators import TechnicalIndicatorsTransformer
from infrastructure.ml_models.tree_based.xgboost_model import XGBoostModel


def _generate_synthetic_ohlcv(n_bars: int = 800, seed: int = 42) -> pd.DataFrame:
    """Genera datos OHLCV sintéticos (random walk) SOLO para que el sistema
    sea ejecutable de punta a punta sin depender de una API de mercado real
    en este esqueleto. En infraestructura real, esto lo reemplaza
    infrastructure/market_data/providers/*.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range(end=datetime.now(timezone.utc), periods=n_bars, freq="h")
    returns = rng.normal(0, 0.002, n_bars)
    close = 100 * np.exp(np.cumsum(returns))
    high = close * (1 + np.abs(rng.normal(0, 0.001, n_bars)))
    low = close * (1 - np.abs(rng.normal(0, 0.001, n_bars)))
    open_ = close * (1 + rng.normal(0, 0.0005, n_bars))
    volume = rng.uniform(1000, 5000, n_bars)

    df = pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=dates
    )
    # asegurar consistencia OHLC
    df["high"] = df[["open", "high", "low", "close"]].max(axis=1)
    df["low"] = df[["open", "high", "low", "close"]].min(axis=1)
    return df


def _make_labels(df_with_features: pd.DataFrame, threshold: float = 0.001) -> pd.Series:
    """Etiqueta cada barra según el retorno futuro a 1 periodo:
    0=down, 1=sideways, 2=up. Solo para poder entrenar el modelo demo."""
    future_return = df_with_features["close"].shift(-1) / df_with_features["close"] - 1
    labels = pd.Series(1, index=df_with_features.index)  # sideways por defecto
    labels[future_return > threshold] = 2
    labels[future_return < -threshold] = 0
    return labels


class _ChampionModelRef:
    """Envoltorio que cumple el Protocol ChampionModelRef del dominio."""

    def __init__(self, model: XGBoostModel, feature_set_id: UUID):
        self.id = uuid4()
        self.feature_set_id = feature_set_id
        self._model = model

    async def predict_proba(self, features: pd.DataFrame):
        return self._model.predict_proba(features)


class InMemoryModelRepository(ModelRepositoryPort):
    """Entrena UN modelo XGBoost en memoria al arrancar (lazy) y lo sirve
    como 'campeón' para cualquier ticker/timeframe solicitado. Es un stub
    de demostración: la implementación real vive en
    infrastructure/persistence/repositories/model_repository_pg.py y
    consulta model_versions con is_champion=True (ver esquema de BD, Fase 3).
    """

    def __init__(self) -> None:
        self._predictions: list[Prediction] = []
        self._champion_cache: dict[str, _ChampionModelRef] = {}

    def _get_or_train_champion(self, ticker_id: UUID, timeframe: str) -> _ChampionModelRef:
        cache_key = f"{ticker_id}:{timeframe}"
        if cache_key in self._champion_cache:
            return self._champion_cache[cache_key]

        raw_ohlcv = _generate_synthetic_ohlcv()
        transformer = TechnicalIndicatorsTransformer()
        features_df = transformer.fit_transform(raw_ohlcv)
        labels = _make_labels(features_df)

        feature_columns = transformer.output_columns()
        clean = features_df[feature_columns].join(labels.rename("label")).dropna()

        model = XGBoostModel()
        model.fit(clean[feature_columns], clean["label"])

        ref = _ChampionModelRef(model, feature_set_id=uuid4())
        ref._feature_columns = feature_columns  # type: ignore[attr-defined]
        ref._last_features_df = clean[feature_columns]  # type: ignore[attr-defined]
        self._champion_cache[cache_key] = ref
        return ref

    async def get_champion_model(self, ticker_id: UUID, timeframe: str):
        return self._get_or_train_champion(ticker_id, timeframe)

    async def save_prediction(self, prediction: Prediction) -> None:
        self._predictions.append(prediction)

    async def get_latest_predictions(self, ticker_id: UUID, limit: int = 50) -> list[Prediction]:
        matching = [p for p in self._predictions if p.ticker_id == ticker_id]
        return sorted(matching, key=lambda p: p.ts, reverse=True)[:limit]

    async def promote_champion(
        self, ticker_id: UUID, timeframe: str, model_name: str, mlflow_run_id: str
    ) -> None:
        # En la implementación Postgres real, esto hace UPDATE sobre model_versions
        # marcando is_champion=TRUE para (ticker_id, timeframe) y desmarcando el anterior.
        pass


class InMemoryFeatureProvider(FeatureProviderPort):
    """Sirve las últimas features ya calculadas por el repositorio de modelos
    (comparten los mismos datos sintéticos en este esqueleto de demostración)."""

    def __init__(self, model_repository: InMemoryModelRepository) -> None:
        self._model_repository = model_repository

    async def get_latest_features(self, ticker_id: UUID, timeframe: str, feature_set_id: UUID):
        champion = self._model_repository._get_or_train_champion(ticker_id, timeframe)
        features_df = champion._last_features_df  # type: ignore[attr-defined]
        latest_ts = features_df.index[-1].to_pydatetime()
        if latest_ts.tzinfo is None:
            latest_ts = latest_ts.replace(tzinfo=timezone.utc)
        return features_df, latest_ts
