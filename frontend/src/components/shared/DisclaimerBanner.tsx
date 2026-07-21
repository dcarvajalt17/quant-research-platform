import React from "react";

interface DisclaimerBannerProps {
  variant: "prediction" | "backtest" | "paper_trading";
}

const MESSAGES: Record<DisclaimerBannerProps["variant"], string> = {
  prediction:
    "Estimación estadística basada en datos históricos. No constituye asesoría financiera ni garantiza resultados futuros.",
  backtest:
    "El rendimiento histórico simulado no garantiza resultados futuros. No considera slippage real ni eventos extremos no representados en los datos.",
  paper_trading:
    "Simulación con ejecución aproximada (precio de cierre de barra). No refleja condiciones reales de mercado ni ejecución de órdenes reales.",
};

export const DisclaimerBanner: React.FC<DisclaimerBannerProps> = ({ variant }) => (
  <div className="disclaimer" role="alert">
    <span className="disclaimer__icon" aria-hidden>ADVERTENCIA</span>
    <p className="disclaimer__text">{MESSAGES[variant]}</p>
  </div>
);
