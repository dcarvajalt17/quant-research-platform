from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True)
class OHLCVBar:
    """Una barra de mercado inmutable. Dato crudo, nunca se modifica tras ingesta."""

    ticker_symbol: str
    timeframe: str
    ts: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    source: str

    def __post_init__(self) -> None:
        if self.high < self.low:
            raise ValueError("high no puede ser menor que low")
        if not (self.low <= self.open <= self.high):
            raise ValueError("open debe estar entre low y high")
        if not (self.low <= self.close <= self.high):
            raise ValueError("close debe estar entre low y high")
        if self.volume < 0:
            raise ValueError("volume no puede ser negativo")
