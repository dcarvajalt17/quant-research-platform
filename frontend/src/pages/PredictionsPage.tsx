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
      setError(err instanceof Error ? err.message : "Error desconocido al generar la predicción");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="app-shell">
      <header className="app-header">
        <div className="app-brand">
          <span className="app-brand__mark">QRP</span>
          <span className="app-brand__name">Quant Research Platform</span>
        </div>
        <span className="app-status">Modo investigación · sin ejecución real</span>
      </header>

      <main className="app-main">
        <DisclaimerBanner variant="prediction" />

        <section className="panel">
          <div className="panel__header">
            <span className="panel__eyebrow">Consulta</span>
          </div>
          <div className="query-form">
            <input
              value={tickerSymbol}
              onChange={(e) => setTickerSymbol(e.target.value)}
              placeholder="EURUSD"
              aria-label="Símbolo del instrumento"
            />
            <input
              value={timeframe}
              onChange={(e) => setTimeframe(e.target.value)}
              placeholder="1h"
              aria-label="Timeframe"
            />
            <input
              value={horizon}
              onChange={(e) => setHorizon(e.target.value)}
              placeholder="1d"
              aria-label="Horizonte de predicción"
            />
            <button onClick={handleGenerate} disabled={loading}>
              {loading ? "Calculando..." : "Generar predicción"}
            </button>
          </div>

          {error && <div className="state-error">{error}</div>}

          {prediction && (
            <ProbabilityGaugeChart
              distribution={{
                probUp: prediction.probUp,
                probDown: prediction.probDown,
                probSideways: prediction.probSideways,
              }}
              lowConfidenceWarning={prediction.lowConfidenceWarning}
            />
          )}
        </section>

        {prediction && (
          <section className="panel">
            <div className="panel__header">
              <span className="panel__title">Variables más influyentes</span>
              <span className="panel__eyebrow">SHAP</span>
            </div>
            <ul className="feature-list">
              {Object.entries(prediction.topContributingFeatures).map(([feature, value]) => (
                <li className="feature-list__row" key={feature}>
                  <span className="feature-list__name">{feature}</span>
                  <span className="feature-list__value mono">{value.toFixed(4)}</span>
                </li>
              ))}
            </ul>
          </section>
        )}
      </main>
    </div>
  );
};
