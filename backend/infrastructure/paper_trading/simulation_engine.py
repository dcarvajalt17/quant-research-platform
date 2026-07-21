from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

import pandas as pd

from core.entities.paper_trading_session import OpenPosition, PaperTradingSession
from infrastructure.risk_management.risk_engine import RiskEngine


@dataclass
class TradeEvent:
    event: str  # "position_opened" | "position_closed" | "position_held" | "no_action" | "session_liquidated"
    details: dict


class PaperTradingSimulationEngine:
    """Procesa una barra nueva a la vez (evento), a diferencia del backtest
    que procesa un histórico completo de una sola vez. Reutiliza la misma
    clase `RiskEngine` que el backtesting — es la garantía de que "cómo se
    hubiera comportado en el pasado" (backtest) y "cómo se comporta ahora"
    (paper trading) son comparables: ninguna lógica de riesgo diverge entre
    ambos modos.
    """

    def __init__(
        self,
        session: PaperTradingSession,
        model: Any,
        risk_engine: RiskEngine,
        min_confidence_threshold: float = 0.10,
        commission_rate: float = 0.0005,
    ) -> None:
        self.session = session
        self.model = model
        self.risk_engine = risk_engine
        self.min_confidence_threshold = min_confidence_threshold
        self.commission_rate = commission_rate
        self.completed_trades: list[dict] = []

    def process_new_bar(self, bar: pd.Series, features_row: pd.DataFrame) -> TradeEvent | None:
        if not self.session.can_accept_new_bar():
            return None

        self.risk_engine.update_state(self.session.current_equity)

        if self.session.open_position:
            return self._check_exit(bar)

        can_open, reason = self.risk_engine.can_open_position(self.session.current_equity)
        if not can_open:
            if "Drawdown" in reason:
                self.session.force_liquidate(reason, bar.name)
                return TradeEvent("session_liquidated", {"reason": reason})
            return None

        return self._evaluate_entry(bar, features_row)

    def _evaluate_entry(self, bar: pd.Series, features_row: pd.DataFrame) -> TradeEvent:
        prediction = self.model.predict_proba(features_row)
        probs = {"up": prediction.prob_up, "down": prediction.prob_down, "sideways": prediction.prob_sideways}
        dominant = max(probs, key=probs.get)
        sorted_probs = sorted(probs.values(), reverse=True)
        confidence_margin = sorted_probs[0] - sorted_probs[1]

        if confidence_margin < self.min_confidence_threshold or dominant == "sideways":
            return TradeEvent("no_action", {"reason": "confianza insuficiente o escenario lateral", "probabilities": probs})

        direction = "long" if dominant == "up" else "short"
        price = float(bar["close"])
        exit_levels = self.risk_engine.calculate_exit_levels(price, direction)

        size_decision = self.risk_engine.calculate_position_size(
            capital=self.session.current_equity,
            entry_price=price,
            stop_loss_price=exit_levels.stop_loss_price or price * 0.98,
            volatility=bar.get("atr_14"),
        )

        self.session.open_position = OpenPosition(
            direction=direction,
            entry_price=price,
            entry_ts=bar.name,
            size=size_decision.size,
            stop_loss_price=exit_levels.stop_loss_price,
            take_profit_price=exit_levels.take_profit_price,
            trailing_stop_distance=exit_levels.trailing_stop_distance,
            highest_price_since_entry=price,
            lowest_price_since_entry=price,
        )

        return TradeEvent(
            "position_opened",
            {"direction": direction, "entry_price": price, "size": size_decision.size, "probabilities": probs},
        )

    def _check_exit(self, bar: pd.Series) -> TradeEvent:
        position = self.session.open_position
        price = float(bar["close"])

        if position.trailing_stop_distance:
            if position.direction == "long":
                position.highest_price_since_entry = max(position.highest_price_since_entry, price)
                new_stop = position.highest_price_since_entry - position.trailing_stop_distance
                if position.stop_loss_price is None or new_stop > position.stop_loss_price:
                    position.stop_loss_price = new_stop
            else:
                position.lowest_price_since_entry = min(position.lowest_price_since_entry, price)
                new_stop = position.lowest_price_since_entry + position.trailing_stop_distance
                if position.stop_loss_price is None or new_stop < position.stop_loss_price:
                    position.stop_loss_price = new_stop

        exit_reason = self._should_exit(position, price)
        if exit_reason is None:
            unrealized = self._unrealized_pnl(position, price)
            return TradeEvent("position_held", {"current_price": price, "unrealized_pnl": unrealized})

        return self._close_position(position, price, exit_reason, bar.name)

    def _should_exit(self, position: OpenPosition, price: float) -> str | None:
        if position.stop_loss_price is not None:
            if (position.direction == "long" and price <= position.stop_loss_price) or (
                position.direction == "short" and price >= position.stop_loss_price
            ):
                return "trailing_stop" if position.trailing_stop_distance else "stop_loss"
        if position.take_profit_price is not None:
            if (position.direction == "long" and price >= position.take_profit_price) or (
                position.direction == "short" and price <= position.take_profit_price
            ):
                return "take_profit"
        return None

    def _close_position(self, position: OpenPosition, exit_price: float, reason: str, exit_ts: datetime) -> TradeEvent:
        pnl = self._unrealized_pnl(position, exit_price)
        commission = abs(position.size * exit_price) * self.commission_rate
        pnl_net = pnl - commission

        equity_before = self.session.current_equity
        self.session.current_equity += pnl_net
        pnl_pct = (pnl_net / equity_before) * 100 if equity_before else 0.0
        self.risk_engine.update_state(self.session.current_equity, trade_pnl_pct=pnl_pct)

        trade_record = {
            "entry_ts": position.entry_ts,
            "exit_ts": exit_ts,
            "direction": position.direction,
            "entry_price": position.entry_price,
            "exit_price": exit_price,
            "quantity": position.size,
            "pnl": pnl_net,
            "exit_reason": reason,
        }
        self.completed_trades.append(trade_record)
        self.session.open_position = None

        return TradeEvent("position_closed", trade_record | {"current_equity": self.session.current_equity})

    @staticmethod
    def _unrealized_pnl(position: OpenPosition, current_price: float) -> float:
        sign = 1 if position.direction == "long" else -1
        return sign * (current_price - position.entry_price) * position.size
