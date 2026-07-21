import React from "react";
import { ProbabilityDistribution } from "../types/prediction";
import { ConfidenceMeter } from "../components/shared/ConfidenceMeter";

interface Props {
  distribution: ProbabilityDistribution;
  lowConfidenceWarning: boolean;
}

const SCENARIOS: { key: keyof ProbabilityDistribution; label: string; modifier: string }[] = [
  { key: "probUp", label: "Subida", modifier: "up" },
  { key: "probSideways", label: "Lateral", modifier: "sideways" },
  { key: "probDown", label: "Bajada", modifier: "down" },
];

export const ProbabilityGaugeChart: React.FC<Props> = ({ distribution, lowConfidenceWarning }) => {
  const values = [distribution.probUp, distribution.probDown, distribution.probSideways].sort(
    (a, b) => b - a
  );
  const confidenceMargin = values[0] - values[1];

  return (
    <div>
      {SCENARIOS.map(({ key, label, modifier }) => {
        const value = distribution[key];
        return (
          <div className="scenario-row" key={key}>
            <span className="scenario-row__label">{label}</span>
            <div className="scenario-row__track">
              <div
                className={`scenario-row__fill scenario-row__fill--${modifier}`}
                style={{ width: `${Math.max(value * 100, 1)}%` }}
              />
            </div>
            <span className="scenario-row__value mono">{(value * 100).toFixed(1)}%</span>
          </div>
        );
      })}

      <ConfidenceMeter confidenceMargin={confidenceMargin} />

      {lowConfidenceWarning && (
        <p className="confidence-warning">
          <span aria-hidden>⚠</span>
          El modelo no muestra un escenario dominante claro — interpretar con cautela adicional.
        </p>
      )}
    </div>
  );
};
