from __future__ import annotations

from datetime import datetime

import backtrader as bt
import pandas as pd

from infrastructure.risk_management.risk_engine import RiskEngine


class ProbabilisticStrategy(bt.Strategy):
    """Estrategia genérica de Backtrader: en cada barra consulta al modelo
    (predict_proba) y decide según el escenario dominante y un margen de
    confianza mínimo. Nunca opera si el modelo está indeciso (escenario
    'sideways' o margen de confianza insuficiente entre las tres
    probabilidades) — esta es la aplicación operativa directa del
    principio de "nunca señales binarias sin indicar incertidumbre".
    """

    params = dict(
        model=None,
        risk_engine=None,
        min_confidence_threshold=0.10,
        feature_window=None,
        commission_rate=0.0005,
    )

    def __init__(self) -> None:
        self.order = None
        self.entry_price: float | None = None
        self.stop_loss_price: float | None = None
        self.take_profit_price: float | None = None
        self.trades_log: list[dict] = []
        self._pending_entry_dt: datetime | None = None

    def next(self) -> None:
        current_dt = self.datas[0].datetime.datetime(0)
        current_equity = self.broker.getvalue()
        self.p.risk_engine.update_state(current_equity)

        if self.position:
            self._check_exit_conditions(current_dt)
            return

        can_open, _reason = self.p.risk_engine.can_open_position(current_equity)
        if not can_open:
            return

        features_row = self._get_features_at(current_dt)
        if features_row is None:
            return

        prediction = self.p.model.predict_proba(features_row)
        probs = {
            "up": prediction.prob_up,
            "down": prediction.prob_down,
            "sideways": prediction.prob_sideways,
        }
        dominant = max(probs, key=probs.get)
        sorted_probs = sorted(probs.values(), reverse=True)
        confidence_margin = sorted_probs[0] - sorted_probs[1]

        if confidence_margin < self.p.min_confidence_threshold or dominant == "sideways":
            return

        direction = "long" if dominant == "up" else "short"
        self._enter_position(direction, current_equity, current_dt)

    def _enter_position(self, direction: str, current_equity: float, dt: datetime) -> None:
        price = float(self.data.close[0])
        exit_levels = self.p.risk_engine.calculate_exit_levels(price, direction)

        size_decision = self.p.risk_engine.calculate_position_size(
            capital=current_equity,
            entry_price=price,
            stop_loss_price=exit_levels.stop_loss_price or price * 0.98,
        )

        self.entry_price = price
        self.stop_loss_price = exit_levels.stop_loss_price
        self.take_profit_price = exit_levels.take_profit_price
        self._pending_entry_dt = dt

        if direction == "long":
            self.order = self.buy(size=size_decision.size)
        else:
            self.order = self.sell(size=size_decision.size)

    def _check_exit_conditions(self, dt: datetime) -> None:
        price = float(self.data.close[0])
        exit_reason = None

        if self.stop_loss_price is not None:
            if (self.position.size > 0 and price <= self.stop_loss_price) or (
                self.position.size < 0 and price >= self.stop_loss_price
            ):
                exit_reason = "stop_loss"

        if exit_reason is None and self.take_profit_price is not None:
            if (self.position.size > 0 and price >= self.take_profit_price) or (
                self.position.size < 0 and price <= self.take_profit_price
            ):
                exit_reason = "take_profit"

        if exit_reason:
            direction = "long" if self.position.size > 0 else "short"
            quantity = abs(self.position.size)
            pnl = (price - self.entry_price) * self.position.size
            commission = abs(quantity * price) * self.p.commission_rate
            pnl_net = pnl - commission

            self.trades_log.append(
                {
                    "entry_ts": self._pending_entry_dt,
                    "exit_ts": dt,
                    "direction": direction,
                    "entry_price": self.entry_price,
                    "exit_price": price,
                    "quantity": quantity,
                    "pnl": pnl_net,
                    "exit_reason": exit_reason,
                }
            )
            self.p.risk_engine.update_state(
                self.broker.getvalue(), trade_pnl_pct=(pnl_net / current_equity_safe(self)) * 100
            )
            self.close()
            self.entry_price = None
            self.stop_loss_price = None
            self.take_profit_price = None

    def _get_features_at(self, dt: datetime) -> pd.DataFrame | None:
        if self.p.feature_window is None:
            return None
        window = self.p.feature_window
        target = pd.Timestamp(dt)
        window_index = window.index
        if window_index.tz is not None:
            target = target.tz_localize(window_index.tz) if target.tz is None else target.tz_convert(window_index.tz)
        elif target.tz is not None:
            target = target.tz_localize(None)

        candidates = window_index[window_index <= target]
        if len(candidates) == 0:
            return None
        return window.loc[[candidates[-1]]]


def current_equity_safe(strategy: ProbabilisticStrategy) -> float:
    equity = strategy.broker.getvalue()
    return equity if equity != 0 else 1.0
