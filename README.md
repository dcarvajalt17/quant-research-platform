# Quant Research Platform

Plataforma de investigación y análisis cuantitativo para mercados financieros,
**con fines educativos y de investigación**. Estima distribuciones de
probabilidad sobre escenarios de mercado (subida / bajada / lateralidad) y
permite evaluar estrategias mediante backtesting y simulación (paper trading).

> ⚠️ **Este sistema no predice el mercado con certeza ni promete ganancias.**
> Todo output de predicción incluye intervalo de confianza y un disclaimer
> no descartable. El rendimiento histórico simulado no garantiza resultados
> futuros.

## Estado de este repositorio

Este es el **esqueleto arquitectónico completo y funcional** del sistema,
siguiendo el diseño de las 11 fases documentadas (arquitectura hexagonal,
base de datos, backend, modelos ML, evaluación, backtesting, paper trading,
dashboard, despliegue y escalabilidad).

**Lo que está implementado y probado end-to-end:**
- Arquitectura hexagonal completa (`core` / `application` / `infrastructure` / `api`)
- Value objects y entidades de dominio con sus reglas de negocio (con tests unitarios)
- Feature engineering real (RSI, MACD, ADX, EMA, SMA, Bollinger, VWAP, ATR, momentum, volatilidad)
- Modelo XGBoost con explicabilidad SHAP, walk-forward validation, detección de overfitting
- Motor de gestión de riesgo (`RiskEngine`) compartido entre backtesting y paper trading
- Endpoint `POST /api/v1/predictions` funcionando de punta a punta (probado con curl)
- Esquema completo de base de datos (TimescaleDB) listo para desplegar
- `docker-compose` funcional (Postgres + Redis + API + dashboard)
- Frontend React/TS con el flujo de predicción conectado a la API real

**Lo que queda como siguiente iteración** (estructura ya prevista en el diseño,
pendiente de implementación): LightGBM, CatBoost, Random Forest, LSTM/GRU/Transformer,
Prophet, ensembles, Optuna tuning end-to-end, motor de backtesting Backtrader/VectorBT,
paper trading en vivo, MLflow registry, drift detection en producción, resto de routers.

## Arranque rápido (desarrollo local, sin Docker)

```bash
cd backend
pip install -r <(poetry export -f requirements.txt --without-hashes) # o usa poetry install
uvicorn api.main:app --reload
```

Prueba el endpoint principal (entrena un XGBoost de demostración en caliente
la primera vez que se llama, sobre datos sintéticos, ya que este esqueleto
no requiere una API de mercado real configurada para poder ejecutarse):

```bash
curl -X POST http://localhost:8000/api/v1/predictions \
  -H "Content-Type: application/json" \
  -d '{"ticker_symbol": "EURUSD", "timeframe": "1h", "horizon": "1d"}'
```

## Arranque con Docker

```bash
cp .env.example .env
docker compose up --build
```

- API: http://localhost:8000/docs
- Dashboard: http://localhost:8080

## Tests

```bash
cd backend
pytest tests/unit -v
```

## Estructura

Ver el documento de arquitectura (Fases 1-11) para el diseño completo. Resumen:

```
backend/
  core/            # Dominio puro: entidades, value objects, ports, excepciones
  application/     # Casos de uso (orquestación)
  infrastructure/  # Adapters: ML, feature engineering, riesgo, backtesting, persistencia
  api/             # FastAPI: routers, schemas, websockets
ml_workers/        # Tareas Celery (entrenamiento, backtesting, drift)
frontend/          # React + TypeScript + Plotly
docker/            # Dockerfiles y esquema SQL inicial
```

## Principios no negociables de este sistema

1. Ninguna predicción se expresa como señal binaria — siempre distribución de probabilidad + intervalo de confianza.
2. No se genera una predicción si no hay un modelo validado (`ModelNotReadyError`) o si los datos están desactualizados (`StaleDataError`).
3. Un modelo solo se promueve a "campeón" si supera walk-forward validation y no muestra sobreajuste — nunca por comparación relativa únicamente.
4. Todo resultado de backtest/paper trading incluye disclaimer no descartable en el dashboard.
5. No existe integración con brokers reales ni ejecución de órdenes reales — el alcance se detiene en simulación, por diseño.
