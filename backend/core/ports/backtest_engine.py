from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import pandas as pd

from core.entities.risk_profile import RiskProfile


class BacktestEnginePort(ABC):
    """Contrato común para motores de backtesting intercambiables
    (VectorBT para exploración masiva, Backtrader para el run oficial)."""

    @abstractmethod
    async def run(
        self,
        model: Any,
        risk_profile: RiskProfile,
        ohlcv_df: pd.DataFrame,
        feature_df: pd.DataFrame,
        initial_capital: float,
    ) -> dict:
        ...
