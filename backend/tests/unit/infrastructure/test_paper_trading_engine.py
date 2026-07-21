from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock
from uuid import uuid4

import pandas as pd
import pytest

from core.entities.paper_trading_session import PaperTradingSession, SessionStatus
from core.entities.risk_profile import RiskProfile
from infrastructure.paper_trading.simulation_engine import PaperTradingSimulationEngine
from infrastructure.risk_management.risk_engine import RiskEngine


def _make_session(initial_capital: float = 10_000.0) -> PaperTradingSession:
    return PaperTradingSession(
        id=uuid4(),
        ticker_id=uuid4(),
        timeframe="1h",
        initial_capital=initial_capital,
        current_equity=initial_capital,
        status=SessionStatus.ACTIVE,
        started_at=datetime.now(timezone.utc),
    )


def _make_risk_profile(**overrides) -> RiskProfile:
    defaults = dict(
        id=uuid4(), name="test", stop_loss_pct=2.0, take_profit_pct=4.0, trailing_stop_pct=None,
        max_risk_per_trade_pct=1.0, max_daily_risk_pct=5.0, max_drawdown_pct=10.0,
        position_sizing_method="fixed",
    )
    defaults.update(overrides)
    return RiskProfile(**defaults)


def _make_bar(ts: datetime, close: float) -> pd.Series:
    bar = pd.Series({"close": close, "atr_14": 1.0}, name=ts)
    return bar


def _make_model_predicting(prob_up: float, prob_down: float, prob_sideways: float) -> MagicMock:
    model = MagicMock()
    prediction = MagicMock()
    prediction.prob_up = prob_up
    prediction.prob_down = prob_down
    prediction.prob_sideways = prob_sideways
    model.predict_proba.return_value = prediction
    return model


class TestPaperTradingSimulationEngine:
    def test_no_action_when_model_is_indecisive(self):
        session = _make_session()
        model = _make_model_predicting(0.34, 0.33, 0.33)
        engine = PaperTradingSimulationEngine(
            session, model, RiskEngine(_make_risk_profile()), min_confidence_threshold=0.10
        )

        event = engine.process_new_bar(_make_bar(datetime.now(timezone.utc), 100.0), pd.DataFrame())

        assert event.event == "no_action"
        assert session.open_position is None

    def test_opens_long_position_when_up_is_dominant_and_confident(self):
        session = _make_session()
        model = _make_model_predicting(0.7, 0.2, 0.1)
        engine = PaperTradingSimulationEngine(session, model, RiskEngine(_make_risk_profile()))

        event = engine.process_new_bar(_make_bar(datetime.now(timezone.utc), 100.0), pd.DataFrame())

        assert event.event == "position_opened"
        assert session.open_position is not None
        assert session.open_position.direction == "long"
        assert session.open_position.entry_price == 100.0

    def test_opens_short_position_when_down_is_dominant(self):
        session = _make_session()
        model = _make_model_predicting(0.1, 0.75, 0.15)
        engine = PaperTradingSimulationEngine(session, model, RiskEngine(_make_risk_profile()))

        event = engine.process_new_bar(_make_bar(datetime.now(timezone.utc), 100.0), pd.DataFrame())

        assert event.event == "position_opened"
        assert session.open_position.direction == "short"

    def test_holds_position_when_price_has_not_hit_exit_levels(self):
        session = _make_session()
        model = _make_model_predicting(0.7, 0.2, 0.1)
        engine = PaperTradingSimulationEngine(session, model, RiskEngine(_make_risk_profile()))
        t0 = datetime.now(timezone.utc)

        engine.process_new_bar(_make_bar(t0, 100.0), pd.DataFrame())
        event = engine.process_new_bar(_make_bar(t0 + timedelta(hours=1), 100.5), pd.DataFrame())

        assert event.event == "position_held"
        assert session.open_position is not None

    def test_closes_position_on_take_profit(self):
        session = _make_session()
        model = _make_model_predicting(0.7, 0.2, 0.1)
        engine = PaperTradingSimulationEngine(session, model, RiskEngine(_make_risk_profile()))
        t0 = datetime.now(timezone.utc)

        engine.process_new_bar(_make_bar(t0, 100.0), pd.DataFrame())  # abre long, TP en 104
        event = engine.process_new_bar(_make_bar(t0 + timedelta(hours=1), 105.0), pd.DataFrame())

        assert event.event == "position_closed"
        assert event.details["exit_reason"] == "take_profit"
        assert session.open_position is None
        assert session.current_equity > session.initial_capital

    def test_closes_position_on_stop_loss(self):
        session = _make_session()
        model = _make_model_predicting(0.7, 0.2, 0.1)
        engine = PaperTradingSimulationEngine(session, model, RiskEngine(_make_risk_profile()))
        t0 = datetime.now(timezone.utc)

        engine.process_new_bar(_make_bar(t0, 100.0), pd.DataFrame())  # abre long, SL en 98
        event = engine.process_new_bar(_make_bar(t0 + timedelta(hours=1), 97.0), pd.DataFrame())

        assert event.event == "position_closed"
        assert event.details["exit_reason"] == "stop_loss"
        assert session.current_equity < session.initial_capital

    def test_trailing_stop_moves_up_with_favorable_price(self):
        session = _make_session()
        model = _make_model_predicting(0.7, 0.2, 0.1)
        risk_profile = _make_risk_profile(trailing_stop_pct=1.0, take_profit_pct=None)
        engine = PaperTradingSimulationEngine(session, model, RiskEngine(risk_profile))
        t0 = datetime.now(timezone.utc)

        engine.process_new_bar(_make_bar(t0, 100.0), pd.DataFrame())  # entra long
        initial_stop = session.open_position.stop_loss_price

        # el precio sube favorablemente: el trailing stop debe subir también
        engine.process_new_bar(_make_bar(t0 + timedelta(hours=1), 110.0), pd.DataFrame())
        assert session.open_position.stop_loss_price > initial_stop

    def test_session_liquidated_when_drawdown_exceeded(self):
        session = _make_session(initial_capital=10_000.0)
        model = _make_model_predicting(0.7, 0.2, 0.1)
        risk_profile = _make_risk_profile(max_drawdown_pct=5.0)
        risk_engine = RiskEngine(risk_profile)
        engine = PaperTradingSimulationEngine(session, model, risk_engine)

        # Establece el pico de equity (10_000) antes de simular la caída;
        # sin esta observación previa, RiskEngine tomaría el primer valor
        # que ve como su propio "pico" y el drawdown calculado sería 0%.
        risk_engine.update_state(10_000.0)

        session.current_equity = 9_000.0  # -10% frente al pico de 10_000
        event = engine.process_new_bar(_make_bar(datetime.now(timezone.utc), 100.0), pd.DataFrame())

        assert event.event == "session_liquidated"
        assert session.status.value == "liquidated"

    def test_ignores_bars_when_session_not_active(self):
        session = _make_session()
        session.stop(datetime.now(timezone.utc))
        model = _make_model_predicting(0.7, 0.2, 0.1)
        engine = PaperTradingSimulationEngine(session, model, RiskEngine(_make_risk_profile()))

        event = engine.process_new_bar(_make_bar(datetime.now(timezone.utc), 100.0), pd.DataFrame())
        assert event is None

    def test_completed_trades_are_recorded(self):
        session = _make_session()
        model = _make_model_predicting(0.7, 0.2, 0.1)
        engine = PaperTradingSimulationEngine(session, model, RiskEngine(_make_risk_profile()))
        t0 = datetime.now(timezone.utc)

        engine.process_new_bar(_make_bar(t0, 100.0), pd.DataFrame())
        engine.process_new_bar(_make_bar(t0 + timedelta(hours=1), 105.0), pd.DataFrame())

        assert len(engine.completed_trades) == 1
        assert engine.completed_trades[0]["exit_reason"] == "take_profit"
