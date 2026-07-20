from __future__ import annotations

from datetime import datetime

import pandas as pd

from core.ports.feature_provider import MarketDataProviderPort

# Mapeo de timeframes del sistema a los intervalos que acepta yfinance.
# yfinance limita el histórico disponible según el intervalo (ver
# _MAX_LOOKBACK_DAYS): intervalos intradía solo permiten ventanas cortas.
_TIMEFRAME_TO_YFINANCE_INTERVAL = {
    "1m": "1m",
    "5m": "5m",
    "15m": "15m",
    "1h": "1h",
    "1d": "1d",
}

_MAX_LOOKBACK_DAYS = {
    "1m": 7,
    "5m": 60,
    "15m": 60,
    "1h": 730,
    "1d": 3650,
}


class YFinanceProvider(MarketDataProviderPort):
    """Adapter de datos de mercado real usando la librería `yfinance`
    (scraping no oficial de Yahoo Finance, gratuito, sin API key).

    Es un buen punto de partida para investigación/educación, pero tiene
    limitaciones a tener en cuenta antes de usarlo para nada serio:
    - No es una API oficial soportada; puede romperse sin aviso.
    - Rate limits no documentados.
    - Para uso en producción real, reemplazar por un proveedor con
      licencia (Alpha Vantage, Polygon.io, Refinitiv, etc.), implementando
      la misma interfaz MarketDataProviderPort — ningún otro módulo del
      sistema necesita cambiar.
    """

    def __init__(self) -> None:
        try:
            import yfinance as yf
        except ImportError as exc:
            raise ImportError(
                "yfinance no está instalado. Ejecuta: pip install yfinance"
            ) from exc
        self._yf = yf

    async def fetch_ohlcv(
        self, symbol: str, timeframe: str, start: datetime, end: datetime
    ) -> pd.DataFrame:
        if timeframe not in _TIMEFRAME_TO_YFINANCE_INTERVAL:
            raise ValueError(
                f"timeframe '{timeframe}' no soportado por YFinanceProvider. "
                f"Opciones: {list(_TIMEFRAME_TO_YFINANCE_INTERVAL)}"
            )

        interval = _TIMEFRAME_TO_YFINANCE_INTERVAL[timeframe]
        requested_days = (end - start).days
        max_days = _MAX_LOOKBACK_DAYS[timeframe]
        if requested_days > max_days:
            raise ValueError(
                f"yfinance limita el intervalo '{interval}' a {max_days} días de "
                f"histórico; se pidieron {requested_days}. Usa un timeframe mayor "
                f"o reduce el rango de fechas."
            )

        raw = self._yf.download(
            symbol,
            start=start,
            end=end,
            interval=interval,
            progress=False,
            auto_adjust=True,
        )

        if raw.empty:
            raise ValueError(
                f"yfinance no devolvió datos para '{symbol}' en el rango solicitado. "
                f"Verifica que el símbolo sea válido (ej. 'EURUSD=X', 'BTC-USD', 'AAPL')."
            )

        return self._normalize_columns(raw)

    async def fetch_economic_calendar(self, start: datetime, end: datetime) -> pd.DataFrame:
        # yfinance no expone calendario económico macro; se deja como
        # DataFrame vacío con el esquema esperado, para que el resto del
        # pipeline (feature engineering) no falle si esta fuente aún no
        # está conectada a un proveedor real (ver Fase 1: fuentes autorizadas).
        return pd.DataFrame(
            columns=["event_name", "country", "impact_level", "scheduled_at", "actual_value"]
        )

    @staticmethod
    def _normalize_columns(raw: pd.DataFrame) -> pd.DataFrame:
        """yfinance devuelve columnas con MultiIndex cuando se piden varios
        tickers, y nombres en mayúscula. Normaliza al esquema interno del
        sistema: open, high, low, close, volume (minúsculas, índice=ts)."""
        df = raw.copy()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [col[0].lower() for col in df.columns]
        else:
            df.columns = [str(col).lower() for col in df.columns]

        required = {"open", "high", "low", "close", "volume"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"yfinance no devolvió las columnas esperadas, faltan: {missing}")

        df.index.name = "ts"
        return df[["open", "high", "low", "close", "volume"]].dropna()
