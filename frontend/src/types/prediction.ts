export interface ProbabilityDistribution {
  probUp: number;
  probDown: number;
  probSideways: number;
}

export interface PredictionResponse {
  predictionId: string;
  tickerSymbol: string;
  generatedAt: string;
  scenarioDominant: "up" | "down" | "sideways";
  probUp: number;
  probDown: number;
  probSideways: number;
  lowConfidenceWarning: boolean;
  confidenceInterval: { lower: number; upper: number };
  topContributingFeatures: Record<string, number>;
  disclaimer: string;
}

export interface PredictionRequest {
  tickerSymbol: string;
  timeframe: string;
  horizon: string;
}
