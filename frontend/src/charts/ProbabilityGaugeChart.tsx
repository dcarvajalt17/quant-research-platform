import React from "react";
import Plot from "react-plotly.js";
import { ProbabilityDistribution } from "../types/prediction";

interface Props {
  distribution: ProbabilityDistribution;
  lowConfidenceWarning: boolean;
}

export const ProbabilityGaugeChart: React.FC<Props> = ({ distribution, lowConfidenceWarning }) => {
  const data: Partial<Plotly.PlotData>[] = [
    {
      type: "bar",
      orientation: "h",
      x: [distribution.probUp, distribution.probSideways, distribution.probDown],
      y: ["Subida", "Lateral", "Bajada"],
      marker: { color: ["#16a34a", "#94a3b8", "#dc2626"] },
      text: [
        `${(distribution.probUp * 100).toFixed(1)}%`,
        `${(distribution.probSideways * 100).toFixed(1)}%`,
        `${(distribution.probDown * 100).toFixed(1)}%`,
      ],
      textposition: "auto",
    },
  ];

  return (
    <div>
      <Plot
        data={data}
        layout={{
          title: "Distribución de probabilidad del escenario",
          xaxis: { range: [0, 1], tickformat: ".0%" },
          height: 260,
          margin: { l: 80, r: 20, t: 40, b: 40 },
        }}
        config={{ displayModeBar: false, responsive: true }}
        style={{ width: "100%" }}
      />
      {lowConfidenceWarning && (
        <p style={{ marginTop: "0.5rem", fontSize: "0.875rem", color: "#b45309" }}>
          ⚠️ El modelo no muestra un escenario dominante claro. La diferencia entre
          probabilidades es baja — interpretar con cautela adicional.
        </p>
      )}
    </div>
  );
};
