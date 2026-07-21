from uuid import uuid4

import numpy as np
import pandas as pd
import pytest

from application.use_cases.run_paper_trading import (
    PaperTradingSessionRepository,
    ProcessNewBarUseCase,
    StartPaperTradingInput,
    StartPaperTradingUseCase,
    StopPaperTradingUseCase,
)
from core.entities.risk_profile import RiskProfile
from infrastructure.feature_engineering.technical_indicators import TechnicalIndicatorsTransformer
from infrastructure.ml_models.tree_based.xgboost_model import XGBoostModel
from infrastructure.risk_management.risk_engine import RiskEngine


def _make_ohlcv(n=300, seed=7):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n, freq="h")
    returns = rng.normal(0, 0.002, n)
    close = 100 * np.exp(np.cumsum(returns))
    high = close * (1 + np.abs(rng.normal(0, 0.001, n)))
    low = close * (1 - np.abs(rng.normal(0, 0.001, n)))
    open_ = close * (1 + rng.normal(0, 0.0005, n))
    volume = rng.uniform(1000, 5000, n)
    df = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=dates)
    df["high"] = df[["open", "high", "low", "close"]].max(axis=1)
    df["low"] = df[["open", "high", "low", "close"]].min(axis=1)
    return df


class TestPaperTradingLifecycle:
    def test_full_session_lifecycle(self):
        ohlcv = _make_ohlcv()
        transformer = TechnicalIndicatorsTransformer()
        features_df = transformer.fit_transform(ohlcv)
        cols = transformer.output_columns()
        clean_features = features_df[cols].dropna()

        # Modelo de juguete: se entrena sobre una etiqueta trivial solo
        # para tener un BaseModel real y funcional en la prueba de flujo.
        labels = pd.Series(1, index=clean_features.index)
        labels.iloc[::3] = 2
        labels.iloc[1::3] = 0
        model = XGBoostModel()
        model.fit(clean_features, labels)

        risk_profile = RiskProfile(
            id=uuid4(), name="test", stop_loss_pct=2.0, take_profit_pct=4.0, trailing_stop_pct=None,
            max_risk_per_trade_pct=1.0, max_daily_risk_pct=5.0, max_drawdown_pct=15.0,
            position_sizing_method="fixed",
        )
        risk_engine = RiskEngine(risk_profile)

        repo = PaperTradingSessionRepository()
        start_use_case = StartPaperTradingUseCase(repo)
        stop_use_case = StopPaperTradingUseCase(repo)
        process_use_case = ProcessNewBarUseCase(repo)

        session_id = start_use_case.execute(
            StartPaperTradingInput(ticker_id=uuid4(), timeframe="1h", initial_capital=10_000.0),
            model=model,
            risk_engine=risk_engine,
        )

        assert repo.get(session_id) is not None
        assert len(repo.list_active()) == 1

        events = []
        for ts in clean_features.index[:50]:
            bar = ohlcv.loc[ts]
            bar.name = ts
            result = process_use_case.execute(session_id, bar, clean_features.loc[[ts]])
            if result:
                events.append(result)

        assert len(events) > 0  # al menos algo pasó en 50 barras

        summary = stop_use_case.execute(session_id)
        assert summary["session_id"] == str(session_id)
        assert "final_equity" in summary
        assert repo.get(session_id).status.value in ("stopped", "liquidated")
        assert len(repo.list_active()) == 0

    def test_stop_raises_for_unknown_session(self):
        repo = PaperTradingSessionRepository()
        use_case = StopPaperTradingUseCase(repo)
        with pytest.raises(ValueError, match="no encontrada"):
            use_case.execute(uuid4())

    def test_process_bar_raises_for_unknown_session(self):
        repo = PaperTradingSessionRepository()
        use_case = ProcessNewBarUseCase(repo)
        with pytest.raises(ValueError, match="No hay motor"):
            use_case.execute(uuid4(), pd.Series({"close": 100.0}), pd.DataFrame())
