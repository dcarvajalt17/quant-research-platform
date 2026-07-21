import React from "react";

interface ConfidenceMeterProps {
  /** Margen entre el escenario dominante y el segundo más probable, 0-1 */
  confidenceMargin: number;
}

/**
 * Elemento de firma visual de la plataforma: una regla graduada horizontal,
 * como un instrumento de laboratorio, en vez de una barra de progreso
 * genérica. La aguja marca qué tan lejos está el escenario dominante de
 * "empate" (0%) frente a "certeza total" (100%) — comunicando que esto es
 * una medición, no una promesa.
 */
export const ConfidenceMeter: React.FC<ConfidenceMeterProps> = ({ confidenceMargin }) => {
  const pct = Math.min(Math.max(confidenceMargin, 0), 1) * 100;
  const ticks = Array.from({ length: 21 }, (_, i) => i * 5);

  return (
    <div className="confidence-meter">
      <div className="confidence-meter__label">
        <span>Margen de confianza del modelo</span>
        <span className="mono">{pct.toFixed(1)}%</span>
      </div>
      <div className="confidence-meter__scale">
        <div className="confidence-meter__ticks">
          {ticks.map((t) => (
            <div
              key={t}
              className={`confidence-meter__tick${t % 20 === 0 ? " confidence-meter__tick--major" : ""}`}
            />
          ))}
        </div>
        <div
          className="confidence-meter__needle"
          style={{ left: `${pct}%` }}
          role="meter"
          aria-valuenow={Math.round(pct)}
          aria-valuemin={0}
          aria-valuemax={100}
          aria-label="Margen de confianza del modelo"
        />
      </div>
    </div>
  );
};
