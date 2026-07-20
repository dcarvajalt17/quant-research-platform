from __future__ import annotations

import hashlib
from uuid import UUID

from application.use_cases.generate_prediction import GeneratePredictionUseCase
from api.settings import settings
from infrastructure.persistence.repositories.in_memory_demo_repository import (
    InMemoryFeatureProvider,
    InMemoryModelRepository,
)

# --- Modo DEMO (datos sintéticos, sin red, funciona siempre) ---
_demo_model_repository = InMemoryModelRepository()
_demo_feature_provider = InMemoryFeatureProvider(_demo_model_repository)

# --- Modo REAL (datos de mercado reales vía yfinance u otro provider) ---
# Se inicializa de forma perezosa (lazy) para no requerir 'yfinance'
# instalado ni red disponible si el usuario solo quiere el modo demo.
_real_model_repository = None
_real_feature_provider = None

# Registro por defecto de símbolos conocidos -> símbolo real en yfinance.
# En producción esto vendría de la tabla `tickers` en Postgres (Fase 3).
DEFAULT_SYMBOL_MAP = {
    "EURUSD": "EURUSD=X",
    "GBPUSD": "GBPUSD=X",
    "BTCUSD": "BTC-USD",
    "ETHUSD": "ETH-USD",
    "AAPL": "AAPL",
    "MSFT": "MSFT",
    "SPY": "SPY",
}


def _resolve_ticker_id_sync(symbol: str) -> UUID:
    digest = hashlib.sha256(symbol.upper().encode()).hexdigest()[:32]
    return UUID(digest)


def _get_real_repositories():
    global _real_model_repository, _real_feature_provider
    if _real_model_repository is None:
        from infrastructure.market_data.providers.yfinance_provider import YFinanceProvider
        from infrastructure.persistence.repositories.real_data_repository import (
            RealDataFeatureProvider,
            RealDataModelRepository,
        )

        provider = YFinanceProvider()
        _real_model_repository = RealDataModelRepository(market_data_provider=provider)
        _real_feature_provider = RealDataFeatureProvider(_real_model_repository)

        for symbol, yf_symbol in DEFAULT_SYMBOL_MAP.items():
            ticker_id = _resolve_ticker_id_sync(symbol)
            _real_model_repository.register_symbol(ticker_id, yf_symbol)

    return _real_model_repository, _real_feature_provider


def get_generate_prediction_use_case(use_real_data: bool = False) -> GeneratePredictionUseCase:
    """Por defecto usa el modo demo (sintético, sin red). Con
    use_real_data=True usa datos de mercado reales a través de
    YFinanceProvider (requiere red y el paquete 'yfinance' instalado)."""
    if use_real_data:
        model_repository, feature_provider = _get_real_repositories()
    else:
        model_repository, feature_provider = _demo_model_repository, _demo_feature_provider

    return GeneratePredictionUseCase(
        model_repository=model_repository,
        feature_provider=feature_provider,
        max_data_staleness_minutes=settings.default_max_data_staleness_minutes,
    )


async def resolve_ticker_id(symbol: str) -> UUID:
    """Resuelve un símbolo (ej. 'EURUSD') a un UUID determinístico y estable.

    En producción esto consulta la tabla `tickers` por symbol; aquí se deriva
    un UUID estable a partir del símbolo para que el mismo ticker siempre
    resuelva al mismo id sin necesitar base de datos en este esqueleto.
    """
    return _resolve_ticker_id_sync(symbol)
