from __future__ import annotations

from datetime import datetime, timedelta, timezone
from uuid import uuid4

from fastapi import APIRouter, HTTPException

from api.dependencies import DEFAULT_SYMBOL_MAP
from api.schemas.backtest_schemas import BacktestRequestSchema, BacktestResponseSchema
from application.use_cases.run_backtest import RunBacktestInput, RunBacktestUseCase
from core.entities.risk_profile import RiskProfile
from core.exceptions.domain_exceptions import InvalidRiskConfigurationError
from infrastructure.backtesting.backtrader_engine import BacktraderEngine
from infrastructure.feature_engineering.technical_indicators import TechnicalIndicatorsTransformer
from infrastructure.ml_models.tree_based.xgboost_model import XGBoostModel

router = APIRouter(prefix="/api/v1/backtests", tags=["backtesting"])


def _make_labels(df, threshold: float = 0.001):
    future_return = df["close"].shift(-1) / df["close"] - 1
    import pandas as pd

    labels = pd.Series(1, index=df.index)
    labels[future_return > threshold] = 2
    labels[future_return < -threshold] = 0
    return labels


@router.post("", response_model=BacktestResponseSchema, status_code=201)
async def run_backtest(request: BacktestRequestSchema) -> BacktestResponseSchema:
    try:
        risk_profile = RiskProfile(
            id=uuid4(),
            name="ad-hoc",
            **request.risk_profile.model_dump(),
        )
    except InvalidRiskConfigurationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    end = datetime.now(timezone.utc)
    start = end - timedelta(days=request.lookback_days)

    if request.use_real_data:
        from infrastructure.market_data.providers.yfinance_provider import YFinanceProvider

        yf_symbol = DEFAULT_SYMBOL_MAP.get(request.ticker_symbol, request.ticker_symbol)
        provider = YFinanceProvider()
        try:
            ohlcv_df = await provider.fetch_ohlcv(yf_symbol, request.timeframe, start, end)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    else:
        # Datos sintéticos deterministas para poder probar el flujo sin red
        import numpy as np
        import pandas as pd

        rng = np.random.default_rng(hash(request.ticker_symbol) % (2**32))
        n = max(request.lookback_days * 24, 300)
        dates = pd.date_range(end=end, periods=n, freq="h")
        returns = rng.normal(0.0, 0.002, n)
        close = 100 * np.exp(np.cumsum(returns))
        high = close * (1 + np.abs(rng.normal(0, 0.001, n)))
        low = close * (1 - np.abs(rng.normal(0, 0.001, n)))
        open_ = close * (1 + rng.normal(0, 0.0005, n))
        volume = rng.uniform(1000, 5000, n)
        ohlcv_df = pd.DataFrame(
            {"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=dates
        )
        ohlcv_df["high"] = ohlcv_df[["open", "high", "low", "close"]].max(axis=1)
        ohlcv_df["low"] = ohlcv_df[["open", "high", "low", "close"]].min(axis=1)

    transformer = TechnicalIndicatorsTransformer()
    features_df = transformer.fit_transform(ohlcv_df)
    labels = _make_labels(features_df)
    cols = transformer.output_columns()

    import pandas as pd

    clean = features_df[cols].join(labels.rename("label")).dropna()
    if len(clean) < 100:
        raise HTTPException(
            status_code=422,
            detail=f"Datos insuficientes tras calcular features: {len(clean)} filas útiles",
        )

    split = int(len(clean) * 0.7)
    model = XGBoostModel()
    model.fit(clean[cols].iloc[:split], clean["label"].iloc[:split])

    val_index = clean.index[split:]
    bt_ohlcv = ohlcv_df.loc[val_index]
    bt_features = clean[cols].loc[val_index]

    engine = BacktraderEngine(min_confidence_threshold=request.min_confidence_threshold)
    use_case = RunBacktestUseCase(engine)

    result = await use_case.execute(
        RunBacktestInput(
            model=model,
            risk_profile=risk_profile,
            ohlcv_df=bt_ohlcv,
            feature_df=bt_features,
            initial_capital=request.initial_capital,
        )
    )

    return BacktestResponseSchema(
        backtest_id=str(result.id),
        ticker_symbol=request.ticker_symbol,
        metrics=result.metrics.__dict__,
    )
