from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from uuid import UUID


class SessionStatus(str, Enum):
    ACTIVE = "active"
    STOPPED = "stopped"
    LIQUIDATED = "liquidated"  # forzado por drawdown máximo


@dataclass
class OpenPosition:
    direction: str  # "long" | "short"
    entry_price: float
    entry_ts: datetime
    size: float
    stop_loss_price: float | None
    take_profit_price: float | None
    trailing_stop_distance: float | None
    highest_price_since_entry: float
    lowest_price_since_entry: float


@dataclass
class PaperTradingSession:
    id: UUID
    ticker_id: UUID
    timeframe: str
    initial_capital: float
    current_equity: float
    status: SessionStatus
    started_at: datetime
    stopped_at: datetime | None = None
    liquidation_reason: str | None = None
    open_position: OpenPosition | None = None

    def can_accept_new_bar(self) -> bool:
        return self.status == SessionStatus.ACTIVE

    def force_liquidate(self, reason: str, at: datetime) -> None:
        self.status = SessionStatus.LIQUIDATED
        self.stopped_at = at
        self.liquidation_reason = reason

    def stop(self, at: datetime) -> None:
        self.status = SessionStatus.STOPPED
        self.stopped_at = at
