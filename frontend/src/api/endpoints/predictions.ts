import { PredictionRequest, PredictionResponse } from "../../types/prediction";

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000";

function toSnakeCasePayload(request: PredictionRequest) {
  return {
    ticker_symbol: request.tickerSymbol,
    timeframe: request.timeframe,
    horizon: request.horizon,
  };
}

function toCamelCaseResponse(raw: any): PredictionResponse {
  return {
    predictionId: raw.prediction_id,
    tickerSymbol: raw.ticker_symbol,
    generatedAt: raw.generated_at,
    scenarioDominant: raw.scenario_dominant,
    probUp: raw.prob_up,
    probDown: raw.prob_down,
    probSideways: raw.prob_sideways,
    lowConfidenceWarning: raw.low_confidence_warning,
    confidenceInterval: raw.confidence_interval,
    topContributingFeatures: raw.top_contributing_features,
    disclaimer: raw.disclaimer,
  };
}

export async function createPrediction(request: PredictionRequest): Promise<PredictionResponse> {
  const response = await fetch(`${API_BASE_URL}/api/v1/predictions`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(toSnakeCasePayload(request)),
  });

  if (!response.ok) {
    const errorBody = await response.json().catch(() => ({}));
    throw new Error(errorBody.detail ?? `Error ${response.status} al generar predicción`);
  }

  const raw = await response.json();
  return toCamelCaseResponse(raw);
}
