import React, { useState } from "react";
import { createPrediction } from "../api/endpoints/predictions";
import { DisclaimerBanner } from "../components/shared/DisclaimerBanner";
import { ProbabilityGaugeChart } from "../charts/ProbabilityGaugeChart";
import { PredictionResponse } from "../types/prediction";

export const PredictionsPage: React.FC = () => {
  const [tickerSymbol, setTickerSymbol] = useState("EURUSD");
  const [timeframe, setTimeframe] = useState("1h");
  const [horizon, setHorizon] = useState("1d");
  const [prediction, setPrediction] = useState<PredictionResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleGenerate = async () => {
    setLoading(true);
    setError(null);
    try {
      const result = await createPrediction({ tickerSymbol, timeframe, horizon });
      setPrediction(result);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Error desconocido");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div style={{ maxWidth: 720, margin: "0 auto", padding: "1.5rem", fontFamily: "sans-serif" }}>
      <h1>Predicciones probabilísticas</h1>
      <DisclaimerBanner variant="prediction" />

      <div style={{ display: "flex", gap: "0.5rem", marginBottom: "1rem" }}>
        <input value={tickerSymbol} onChange={(e) => setTickerSymbol(e.target.value)} placeholder="EURUSD" />
        <input value={timeframe} onChange={(e) => setTimeframe(e.target.value)} placeholder="1h" />
        <input value={horizon} onChange={(e) => setHorizon(e.target.value)} placeholder="1d" />
        <button onClick={handleGenerate} disabled={loading}>
          {loading ? "Generando..." : "Generar predicción"}
        </button>
      </div>

      {error && <p style={{ color: "#dc2626" }}>{error}</p>}

      {prediction && (
        <div>
          <ProbabilityGaugeChart
            distribution={{
              probUp: prediction.probUp,
              probDown: prediction.probDown,
              probSideways: prediction.probSideways,
            }}
            lowConfidenceWarning={prediction.lowConfidenceWarning}
          />
          <p>
            Intervalo de confianza: [{(prediction.confidenceInterval.lower * 100).toFixed(1)}%,{" "}
            {(prediction.confidenceInterval.upper * 100).toFixed(1)}%]
          </p>
          <h3>Variables más influyentes (SHAP)</h3>
          <ul>
            {Object.entries(prediction.topContributingFeatures).map(([feature, value]) => (
              <li key={feature}>
                {feature}: {value.toFixed(4)}
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
};
