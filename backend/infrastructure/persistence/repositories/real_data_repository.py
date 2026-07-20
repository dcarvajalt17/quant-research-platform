from __future__ import annotations

from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4

import pandas as pd

from core.entities.prediction import Prediction
from core.ports.feature_provider import FeatureProviderPort, MarketDataProviderPort
from core.ports.model_repository import ModelRepositoryPort
from infrastructure.feature_engineering.technical_indicators import TechnicalIndicatorsTransformer
from infrastructure.ml_models.tree_based.xgboost_model import XGBoostModel


def _make_labels(df_with_features: pd.DataFrame, threshold: float = 0.001) -> pd.Series:
    """Etiqueta cada barra según el retorno futuro a 1 periodo:
    0=down, 1=sideways, 2=up. `threshold` es el umbral mínimo de retorno
    para considerar que hubo movimiento direccional (evita etiquetar
    ruido de microestructura como tendencia)."""
    future_return = df_with_features["close"].shift(-1) / df_with_features["close"] - 1
    labels = pd.Series(1, index=df_with_features.index)
    labels[future_return > threshold] = 2
    labels[future_return < -threshold] = 0
    return labels


class _ChampionModelRef:
    def __init__(self, model: XGBoostModel, feature_set_id: UUID):
        self.id = uuid4()
        self.feature_set_id = feature_set_id
        self._model = model

    async def predict_proba(self, features: pd.DataFrame):
        return self._model.predict_proba(features)


class RealDataModelRepository(ModelRepositoryPort):
    """Entrena un modelo (XGBoost por defecto) sobre datos de mercado REALES,
    obtenidos vía un MarketDataProviderPort concreto (ej. YFinanceProvider).

    Sigue siendo una implementación de demostración en un sentido: entrena
    en memoria bajo demanda y no persiste en Postgres/MLflow (eso es la
    siguiente pieza a conectar, ver infrastructure/persistence). Pero a
    diferencia de InMemoryModelRepository, aquí el modelo SÍ ve datos de
    mercado reales, no un random walk sintético.
    """

    def __init__(
        self,
        market_data_provider: MarketDataProviderPort,
        lookback_days: int = 90,
        label_threshold: float = 0.001,
    ) -> None:
        self._market_data_provider = market_data_provider
        self._lookback_days = lookback_days
        self._label_threshold = label_threshold
        self._predictions: list[Prediction] = []
        self._champion_cache: dict[str, _ChampionModelRef] = {}
        self._symbol_by_ticker_id: dict[UUID, str] = {}

    def register_symbol(self, ticker_id: UUID, symbol: str) -> None:
        """Asocia un ticker_id (UUID interno) con el símbolo real que debe
        pedirse al proveedor de datos (ej. 'EURUSD=X', 'BTC-USD', 'AAPL')."""
        self._symbol_by_ticker_id[ticker_id] = symbol

    async def _get_or_train_champion(self, ticker_id: UUID, timeframe: str) -> _ChampionModelRef:
        cache_key = f"{ticker_id}:{timeframe}"
        if cache_key in self._champion_cache:
            return self._champion_cache[cache_key]

        symbol = self._symbol_by_ticker_id.get(ticker_id)
        if symbol is None:
            raise ValueError(
                f"No hay símbolo registrado para ticker_id={ticker_id}. "
                f"Usa register_symbol(ticker_id, 'EURUSD=X') antes de predecir."
            )

        end = datetime.now(timezone.utc)
        start = end - timedelta(days=self._lookback_days)
        raw_ohlcv = await self._market_data_provider.fetch_ohlcv(symbol, timeframe, start, end)

        transformer = TechnicalIndicatorsTransformer()
        features_df = transformer.fit_transform(raw_ohlcv)
        labels = _make_labels(features_df, threshold=self._label_threshold)

        feature_columns = transformer.output_columns()
        clean = features_df[feature_columns].join(labels.rename("label")).dropna()

        if len(clean) < 100:
            raise ValueError(
                f"Datos insuficientes tras calcular features para {symbol}/{timeframe}: "
                f"{len(clean)} filas útiles. Aumenta lookback_days o usa un timeframe "
                f"con más histórico disponible."
            )

        model = XGBoostModel()
        model.fit(clean[feature_columns], clean["label"])

        ref = _ChampionModelRef(model, feature_set_id=uuid4())
        ref._feature_columns = feature_columns  # type: ignore[attr-defined]
        ref._last_features_df = clean[feature_columns]  # type: ignore[attr-defined]
        self._champion_cache[cache_key] = ref
        return ref

    async def get_champion_model(self, ticker_id: UUID, timeframe: str):
        return await self._get_or_train_champion(ticker_id, timeframe)

    async def save_prediction(self, prediction: Prediction) -> None:
        self._predictions.append(prediction)

    async def get_latest_predictions(self, ticker_id: UUID, limit: int = 50) -> list[Prediction]:
        matching = [p for p in self._predictions if p.ticker_id == ticker_id]
        return sorted(matching, key=lambda p: p.ts, reverse=True)[:limit]

    async def promote_champion(
        self, ticker_id: UUID, timeframe: str, model_name: str, mlflow_run_id: str
    ) -> None:
        pass


class RealDataFeatureProvider(FeatureProviderPort):
    """Sirve las últimas features ya calculadas por RealDataModelRepository
    a partir de datos de mercado reales."""

    def __init__(self, model_repository: RealDataModelRepository) -> None:
        self._model_repository = model_repository

    async def get_latest_features(self, ticker_id: UUID, timeframe: str, feature_set_id: UUID):
        champion = await self._model_repository._get_or_train_champion(ticker_id, timeframe)
        features_df = champion._last_features_df  # type: ignore[attr-defined]
        latest_ts = features_df.index[-1]
        if hasattr(latest_ts, "to_pydatetime"):
            latest_ts = latest_ts.to_pydatetime()
        if latest_ts.tzinfo is None:
            latest_ts = latest_ts.replace(tzinfo=timezone.utc)
        return features_df, latest_ts
