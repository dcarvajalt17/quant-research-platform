from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from api.dependencies import get_generate_prediction_use_case, resolve_ticker_id
from api.schemas.prediction_schemas import PredictionRequestSchema, PredictionResponseSchema
from application.use_cases.generate_prediction import GeneratePredictionInput
from core.exceptions.domain_exceptions import ModelNotReadyError, StaleDataError

router = APIRouter(prefix="/api/v1/predictions", tags=["predictions"])


@router.post("", response_model=PredictionResponseSchema, status_code=201)
async def create_prediction(request: PredictionRequestSchema) -> PredictionResponseSchema:
    ticker_id = await resolve_ticker_id(request.ticker_symbol)
    use_case = get_generate_prediction_use_case(use_real_data=request.use_real_data)

    try:
        prediction = await use_case.execute(
            GeneratePredictionInput(
                ticker_id=ticker_id,
                timeframe=request.timeframe,
                horizon=request.horizon,
            )
        )
    except ModelNotReadyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except StaleDataError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        # Errores de datos insuficientes / símbolo no registrado / límites
        # de yfinance (ver YFinanceProvider y RealDataModelRepository)
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    summary = prediction.to_summary()
    return PredictionResponseSchema(
        prediction_id=prediction.id,
        ticker_symbol=request.ticker_symbol,
        generated_at=prediction.ts,
        scenario_dominant=summary["scenario_dominant"],
        prob_up=summary["prob_up"],
        prob_down=summary["prob_down"],
        prob_sideways=summary["prob_sideways"],
        low_confidence_warning=summary["low_confidence_warning"],
        confidence_interval=summary["confidence_interval"],
        top_contributing_features=prediction.shap_top_features,
    )


@router.get("/{ticker_symbol}/latest", response_model=list[PredictionResponseSchema])
async def get_latest_predictions(ticker_symbol: str, limit: int = 20) -> list[PredictionResponseSchema]:
    ticker_id = await resolve_ticker_id(ticker_symbol)
    use_case = get_generate_prediction_use_case(use_real_data=False)
    predictions = await use_case._model_repository.get_latest_predictions(ticker_id, limit)

    return [
        PredictionResponseSchema(
            prediction_id=p.id,
            ticker_symbol=ticker_symbol,
            generated_at=p.ts,
            **{k: v for k, v in p.to_summary().items() if k != "disclaimer"},
            top_contributing_features=p.shap_top_features,
        )
        for p in predictions
    ]
