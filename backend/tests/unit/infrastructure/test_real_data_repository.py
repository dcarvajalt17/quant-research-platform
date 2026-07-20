from datetime import datetime, timedelta, timezone
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest

from core.ports.feature_provider import MarketDataProviderPort
from infrastructure.persistence.repositories.real_data_repository import (
    RealDataFeatureProvider,
    RealDataModelRepository,
)


class FakeMarketDataProvider(MarketDataProviderPort):
    """Doble de prueba que simula lo que devolvería YFinanceProvider,
    sin necesitar red real. Genera un random walk con la misma forma
    exacta (columnas, tipos, índice temporal) que produce
    YFinanceProvider._normalize_columns(), para validar que
    RealDataModelRepository consume correctamente esa interfaz.
    """

    def __init__(self, n_bars: int = 400, seed: int = 3):
        self.n_bars = n_bars
        self.seed = seed
        self.fetch_calls: list[tuple[str, str]] = []

    async def fetch_ohlcv(self, symbol, timeframe, start, end):
        self.fetch_calls.append((symbol, timeframe))
        rng = np.random.default_rng(self.seed)
        dates = pd.date_range(end=end, periods=self.n_bars, freq="h")
        returns = rng.normal(0, 0.002, self.n_bars)
        close = 100 * np.exp(np.cumsum(returns))
        high = close * (1 + np.abs(rng.normal(0, 0.001, self.n_bars)))
        low = close * (1 - np.abs(rng.normal(0, 0.001, self.n_bars)))
        open_ = close * (1 + rng.normal(0, 0.0005, self.n_bars))
        volume = rng.uniform(1000, 5000, self.n_bars)
        df = pd.DataFrame(
            {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
            index=dates,
        )
        df.index.name = "ts"
        df["high"] = df[["open", "high", "low", "close"]].max(axis=1)
        df["low"] = df[["open", "high", "low", "close"]].min(axis=1)
        return df

    async def fetch_economic_calendar(self, start, end):
        return pd.DataFrame()


@pytest.mark.asyncio
class TestRealDataModelRepository:
    async def test_raises_if_symbol_not_registered(self):
        repo = RealDataModelRepository(market_data_provider=FakeMarketDataProvider())
        with pytest.raises(ValueError, match="No hay símbolo registrado"):
            await repo.get_champion_model(uuid4(), "1h")

    async def test_trains_and_serves_champion_for_registered_symbol(self):
        provider = FakeMarketDataProvider()
        repo = RealDataModelRepository(market_data_provider=provider)
        ticker_id = uuid4()
        repo.register_symbol(ticker_id, "EURUSD=X")

        champion = await repo.get_champion_model(ticker_id, "1h")

        assert champion is not None
        assert provider.fetch_calls == [("EURUSD=X", "1h")]

    async def test_champion_is_cached_after_first_training(self):
        provider = FakeMarketDataProvider()
        repo = RealDataModelRepository(market_data_provider=provider)
        ticker_id = uuid4()
        repo.register_symbol(ticker_id, "BTC-USD")

        await repo.get_champion_model(ticker_id, "1h")
        await repo.get_champion_model(ticker_id, "1h")

        # Solo debió llamarse al proveedor de datos UNA vez (cache de campeón)
        assert len(provider.fetch_calls) == 1

    async def test_insufficient_data_raises_clear_error(self):
        provider = FakeMarketDataProvider(n_bars=20)  # muy pocas barras
        repo = RealDataModelRepository(market_data_provider=provider)
        ticker_id = uuid4()
        repo.register_symbol(ticker_id, "AAPL")

        with pytest.raises(ValueError, match="Datos insuficientes"):
            await repo.get_champion_model(ticker_id, "1h")

    async def test_feature_provider_returns_features_and_recent_timestamp(self):
        provider = FakeMarketDataProvider()
        repo = RealDataModelRepository(market_data_provider=provider)
        ticker_id = uuid4()
        repo.register_symbol(ticker_id, "MSFT")

        feature_provider = RealDataFeatureProvider(repo)
        features_df, latest_ts = await feature_provider.get_latest_features(
            ticker_id, "1h", uuid4()
        )

        assert len(features_df) > 0
        assert isinstance(latest_ts, datetime)
        assert latest_ts.tzinfo is not None
        staleness = (datetime.now(timezone.utc) - latest_ts).total_seconds()
        assert staleness < timedelta(days=1).total_seconds()

    async def test_full_prediction_flow_with_real_data_shape(self):
        """Simula el flujo completo que hace GeneratePredictionUseCase,
        end-to-end, usando el doble de proveedor de datos."""
        provider = FakeMarketDataProvider()
        repo = RealDataModelRepository(market_data_provider=provider)
        ticker_id = uuid4()
        repo.register_symbol(ticker_id, "SPY")

        champion = await repo.get_champion_model(ticker_id, "1h")
        feature_provider = RealDataFeatureProvider(repo)
        features_df, _ = await feature_provider.get_latest_features(ticker_id, "1h", uuid4())

        output = await champion.predict_proba(features_df)

        total = output.prob_up + output.prob_down + output.prob_sideways
        assert total == pytest.approx(1.0, abs=1e-3)
        assert len(output.shap_top_features) > 0
