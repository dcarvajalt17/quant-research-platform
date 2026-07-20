from __future__ import annotations

import numpy as np
import pandas as pd

from infrastructure.feature_engineering.base_transformer import FeatureTransformer


class TechnicalIndicatorsTransformer(FeatureTransformer):
    """Calcula el set estándar de indicadores técnicos usados como features:
    RSI, MACD, ADX, EMA, SMA, Bandas de Bollinger, VWAP, ATR, Momentum,
    retornos logarítmicos y volatilidad histórica.

    Espera un DataFrame con columnas: open, high, low, close, volume,
    indexado por timestamp.
    """

    def __init__(
        self,
        rsi_period: int = 14,
        macd_fast: int = 12,
        macd_slow: int = 26,
        macd_signal: int = 9,
        bollinger_period: int = 20,
        bollinger_std: float = 2.0,
        atr_period: int = 14,
        adx_period: int = 14,
    ) -> None:
        self.rsi_period = rsi_period
        self.macd_fast, self.macd_slow, self.macd_signal = macd_fast, macd_slow, macd_signal
        self.bollinger_period, self.bollinger_std = bollinger_period, bollinger_std
        self.atr_period = atr_period
        self.adx_period = adx_period
        self._columns: list[str] = []

    def fit(self, df: pd.DataFrame) -> "TechnicalIndicatorsTransformer":
        return self  # fórmulas determinísticas, sin estado que aprender

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        required = {"open", "high", "low", "close", "volume"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Faltan columnas requeridas para indicadores técnicos: {missing}")

        out = df.copy()

        out["ema_20"] = out["close"].ewm(span=20, adjust=False).mean()
        out["sma_20"] = out["close"].rolling(20).mean()
        out["sma_50"] = out["close"].rolling(50).mean()

        out["rsi_14"] = self._rsi(out["close"], self.rsi_period)

        macd_line = (
            out["close"].ewm(span=self.macd_fast, adjust=False).mean()
            - out["close"].ewm(span=self.macd_slow, adjust=False).mean()
        )
        out["macd"] = macd_line
        out["macd_signal"] = macd_line.ewm(span=self.macd_signal, adjust=False).mean()
        out["macd_histogram"] = out["macd"] - out["macd_signal"]

        mid = out["close"].rolling(self.bollinger_period).mean()
        std = out["close"].rolling(self.bollinger_period).std()
        out["bollinger_upper"] = mid + self.bollinger_std * std
        out["bollinger_lower"] = mid - self.bollinger_std * std
        out["bollinger_width"] = (out["bollinger_upper"] - out["bollinger_lower"]) / mid

        out["atr_14"] = self._atr(out, self.atr_period)
        out["adx_14"] = self._adx(out, self.adx_period)

        typical_price = (out["high"] + out["low"] + out["close"]) / 3
        cum_vol = out["volume"].cumsum().replace(0, np.nan)
        out["vwap"] = (typical_price * out["volume"]).cumsum() / cum_vol

        out["momentum_10"] = out["close"] - out["close"].shift(10)
        out["log_return"] = np.log(out["close"] / out["close"].shift(1))
        out["historical_volatility_20"] = out["log_return"].rolling(20).std() * np.sqrt(252)

        self._columns = [c for c in out.columns if c not in df.columns]
        return out

    def output_columns(self) -> list[str]:
        return self._columns

    @staticmethod
    def _rsi(close: pd.Series, period: int) -> pd.Series:
        delta = close.diff()
        gain = delta.clip(lower=0).rolling(period).mean()
        loss = (-delta.clip(upper=0)).rolling(period).mean()
        rs = gain / loss.replace(0, np.nan)
        return 100 - (100 / (1 + rs))

    @staticmethod
    def _atr(df: pd.DataFrame, period: int) -> pd.Series:
        prev_close = df["close"].shift(1)
        tr = pd.concat(
            [
                df["high"] - df["low"],
                (df["high"] - prev_close).abs(),
                (df["low"] - prev_close).abs(),
            ],
            axis=1,
        ).max(axis=1)
        return tr.rolling(period).mean()

    @staticmethod
    def _adx(df: pd.DataFrame, period: int) -> pd.Series:
        up_move = df["high"].diff()
        down_move = -df["low"].diff()
        plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
        minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
        atr = TechnicalIndicatorsTransformer._atr(df, period)
        plus_di = 100 * pd.Series(plus_dm, index=df.index).rolling(period).mean() / atr
        minus_di = 100 * pd.Series(minus_dm, index=df.index).rolling(period).mean() / atr
        dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di)
        return dx.rolling(period).mean()
