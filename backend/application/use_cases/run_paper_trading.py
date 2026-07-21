from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from uuid import UUID, uuid4

from core.entities.paper_trading_session import PaperTradingSession, SessionStatus
from infrastructure.backtesting.metrics_calculator import MetricsCalculator


@dataclass
class StartPaperTradingInput:
    ticker_id: UUID
    timeframe: str
    initial_capital: float = 10_000.0


class PaperTradingSessionRepository:
    """Repositorio in-memory de sesiones de paper trading. Mantiene el
    mismo patrón que InMemoryModelRepository (Fase 4): persistencia real
    en Postgres es la evolución natural (tabla paper_trading_sessions ya
    definida en el esquema, Fase 3), pero el ciclo de vida y las reglas
    de negocio son idénticas independientemente del backend de storage.
    """

    def __init__(self) -> None:
        self._sessions: dict[UUID, PaperTradingSession] = {}
        self._engines: dict[UUID, object] = {}  # UUID -> PaperTradingSimulationEngine

    def save(self, session: PaperTradingSession, engine: object) -> None:
        self._sessions[session.id] = session
        self._engines[session.id] = engine

    def get(self, session_id: UUID) -> PaperTradingSession | None:
        return self._sessions.get(session_id)

    def get_engine(self, session_id: UUID):
        return self._engines.get(session_id)

    def list_active(self) -> list[PaperTradingSession]:
        return [s for s in self._sessions.values() if s.can_accept_new_bar()]


class StartPaperTradingUseCase:
    def __init__(self, session_repository: PaperTradingSessionRepository) -> None:
        self._session_repository = session_repository

    def execute(self, input_dto: StartPaperTradingInput, model, risk_engine) -> UUID:
        from infrastructure.paper_trading.simulation_engine import PaperTradingSimulationEngine

        session = PaperTradingSession(
            id=uuid4(),
            ticker_id=input_dto.ticker_id,
            timeframe=input_dto.timeframe,
            initial_capital=input_dto.initial_capital,
            current_equity=input_dto.initial_capital,
            status=SessionStatus.ACTIVE,
            started_at=datetime.now(timezone.utc),
        )
        engine = PaperTradingSimulationEngine(session=session, model=model, risk_engine=risk_engine)
        self._session_repository.save(session, engine)
        return session.id


class StopPaperTradingUseCase:
    def __init__(self, session_repository: PaperTradingSessionRepository) -> None:
        self._session_repository = session_repository
        self._metrics_calculator = MetricsCalculator()

    def execute(self, session_id: UUID) -> dict:
        session = self._session_repository.get(session_id)
        if session is None:
            raise ValueError(f"Sesión de paper trading no encontrada: {session_id}")

        session.stop(datetime.now(timezone.utc))

        engine = self._session_repository.get_engine(session_id)
        trades = getattr(engine, "completed_trades", [])

        return {
            "session_id": str(session_id),
            "final_equity": session.current_equity,
            "total_trades": len(trades),
            "return_pct": (
                (session.current_equity - session.initial_capital) / session.initial_capital * 100
                if session.initial_capital
                else 0.0
            ),
        }


class ProcessNewBarUseCase:
    """Avanza todas las sesiones activas un paso, dada la última barra
    disponible para su ticker/timeframe. Pensado para ser invocado
    periódicamente (ver ml_workers/tasks/paper_trading_tasks.py, Fase 8),
    aquí expuesto como use case sincrónico simple para poder probarlo
    y usarlo también bajo demanda desde la API."""

    def __init__(self, session_repository: PaperTradingSessionRepository) -> None:
        self._session_repository = session_repository

    def execute(self, session_id: UUID, bar, features_row) -> dict | None:
        engine = self._session_repository.get_engine(session_id)
        if engine is None:
            raise ValueError(f"No hay motor de simulación para la sesión {session_id}")

        event = engine.process_new_bar(bar, features_row)
        if event is None:
            return None
        return {"event": event.event, "details": event.details}
