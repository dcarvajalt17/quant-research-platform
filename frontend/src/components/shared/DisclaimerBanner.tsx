import React from "react";

interface DisclaimerBannerProps {
  variant: "prediction" | "backtest" | "paper_trading";
}

const MESSAGES: Record<DisclaimerBannerProps["variant"], string> = {
  prediction:
    "Esta es una estimación estadística basada en datos históricos. No constituye asesoría financiera ni garantiza resultados futuros.",
  backtest:
    "El rendimiento histórico simulado no garantiza resultados futuros. No considera slippage real ni eventos extremos no representados en los datos.",
  paper_trading:
    "Simulación con ejecución aproximada (precio de cierre de barra). No refleja condiciones reales de mercado ni ejecución de órdenes reales.",
};

export const DisclaimerBanner: React.FC<DisclaimerBannerProps> = ({ variant }) => (
  <div
    role="alert"
    style={{
      display: "flex",
      alignItems: "flex-start",
      gap: "0.5rem",
      borderRadius: "6px",
      border: "1px solid #fcd34d",
      backgroundColor: "#fffbeb",
      padding: "0.75rem 1rem",
      fontSize: "0.875rem",
      color: "#78350f",
      marginBottom: "1rem",
    }}
  >
    <span aria-hidden>⚠️</span>
    <p style={{ margin: 0 }}>{MESSAGES[variant]}</p>
  </div>
);
