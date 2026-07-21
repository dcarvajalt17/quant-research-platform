# Instructivo del Modelo — Quant Research Platform

## 1. Qué es y qué NO es este sistema

Es una plataforma de **investigación y análisis cuantitativo educativo**. Estima
la probabilidad de tres escenarios de mercado (subida / bajada / lateralidad)
a partir de datos históricos, y permite poner a prueba esas estimaciones
mediante backtesting.

**No es** un sistema de trading automatizado, no ejecuta órdenes reales, no
garantiza rentabilidad, y ningún resultado debe interpretarse como asesoría
financiera. Cada predicción y cada backtest incluyen un disclaimer que no
puede omitirse.

---

## 2. El flujo completo, de principio a fin

```
Datos de mercado (OHLCV)
        │
        ▼
Feature engineering  ──► RSI, MACD, ADX, EMA/SMA, Bollinger, VWAP,
        │                 ATR, momentum, retornos log, volatilidad
        ▼
Modelo entrenado  ──► XGBoost / LightGBM / CatBoost / Random Forest /
        │              LSTM / GRU / Transformer
        ▼
predict_proba()  ──► SIEMPRE tres probabilidades (suman 1.0)
        │             + intervalo de confianza (bootstrap)
        │             + variables más influyentes (SHAP / gradientes)
        ▼
   ┌────┴────┐
   ▼         ▼
Predicción   Backtesting
puntual      (Backtrader + gestión de riesgo)
   │         │
   ▼         ▼
API REST → Dashboard, con disclaimer obligatorio en ambos casos
```

---

## 3. Cómo se generan las variables (features)

Todo se calcula matemáticamente sobre las barras OHLCV (open, high, low,
close, volume) — nada se inventa ni se aproxima con placeholders. El módulo
`TechnicalIndicatorsTransformer` calcula, entre otros:

| Variable | Qué mide |
|---|---|
| **RSI (14)** | Velocidad y magnitud de cambios recientes de precio (sobrecompra/sobreventa) |
| **MACD** | Relación entre dos medias móviles exponenciales — momentum de tendencia |
| **ADX** | Fuerza de la tendencia (no su dirección) |
| **Bandas de Bollinger** | Volatilidad relativa al precio (ancho de banda) |
| **ATR** | Volatilidad absoluta en unidades de precio (usada también en gestión de riesgo) |
| **VWAP** | Precio promedio ponderado por volumen |
| **Momentum / retorno logarítmico** | Dirección y magnitud del movimiento reciente |
| **Volatilidad histórica (20 periodos)** | Dispersión anualizada de retornos |

A esto se suman variables temporales (hora, día de la semana codificados
como seno/coseno para evitar discontinuidades) y variables de régimen de
mercado (si el mercado está en tendencia o lateral, si la volatilidad está
en percentil alto).

---

## 3.1. Sentimiento de noticias (nuevo)

Además de los indicadores técnicos, el sistema puede incorporar sentimiento
de noticias como feature adicional. **No usa un solo método** — combina dos
analizadores porque cada uno tiene un punto ciego distinto:

| Analizador | Bueno para | Se le escapa |
|---|---|---|
| **Loughran-McDonald** | Lenguaje financiero formal (reportes 10-K, "impairment", "going concern", "litigation") | Titulares periodísticos informales ("soars", "beat estimates") |
| **VADER** | Titulares informales de prensa ("stock soars", "shares plunge") | Matices financieros formales específicos del dominio |

El `CompositeSentimentAnalyzer` combina ambos ponderando por la **confianza**
de cada uno en ese texto particular — si ninguno reconoce nada, el resultado
es honestamente "sin señal" (polaridad 0, confianza 0), no un número inventado.

De cada ventana de noticias se derivan tres features: `sentiment_score_mean`
(tono promedio ponderado), `sentiment_score_momentum` (si el tono mejora o
empeora), y `news_volume` (un pico de noticias es información en sí mismo,
más allá de su tono).

**Limitación honesta:** el recolector de noticias (`RSSNewsCollector`) usa
feeds RSS públicos, que solo exponen noticias recientes (24-72h típicamente)
— no hay forma de pedir un histórico arbitrario sin una API de noticias con
licencia. Para investigación con historia de sentimiento larga, se necesita
un proveedor de pago. Redes sociales (Twitter/X, Reddit) no están conectadas
todavía — seguirían el mismo patrón (`NewsCollectorPort`) si se agregan.

---

## 4. Los modelos disponibles

Todos implementan la misma interfaz (`BaseModel`), lo que significa que son
**intercambiables**: el mismo pipeline de entrenamiento, evaluación y
backtesting funciona igual sin importar cuál se use.

| Modelo | Familia | Cuándo tiende a rendir mejor |
|---|---|---|
| **XGBoost** | Árboles (boosting) | Relaciones no lineales con relativamente pocos datos |
| **LightGBM** | Árboles (boosting) | Datasets grandes, entrenamiento rápido |
| **CatBoost** | Árboles (boosting) | Mayor estabilidad entre distintos periodos de mercado |
| **Random Forest** | Árboles (bagging) | Baseline conservador, menos propenso a sobreajuste agresivo |
| **LSTM / GRU** | Redes recurrentes | Dependencias temporales secuenciales (una barra depende de las anteriores en orden) |
| **Transformer** | Atención | Relaciones no contiguas en el tiempo (ej. un patrón de hace 20 barras relevante hoy) |

Ningún modelo es "el mejor" de forma universal — por eso el sistema está
diseñado para entrenarlos y compararlos, no para asumir de antemano cuál usar.

---

## 5. Cómo se interpreta una predicción

Ejemplo de respuesta real del endpoint `POST /api/v1/predictions`:

```json
{
  "scenario_dominant": "up",
  "prob_up": 0.42,
  "prob_down": 0.31,
  "prob_sideways": 0.27,
  "low_confidence_warning": true,
  "confidence_interval": { "lower": 0.35, "upper": 0.49 },
  "disclaimer": "Estimación estadística basada en datos históricos..."
}
```

**Cómo leer esto correctamente:**
- El modelo da un 42% a que suba, no una certeza de que subirá.
- `low_confidence_warning: true` significa que la diferencia entre el
  escenario dominante (42%) y el segundo más probable (31%) es menor al 10%
  — el modelo está, en la práctica, indeciso. **Esta señal debe respetarse**:
  operar en estas condiciones equivale a apostar sobre ruido.
- El intervalo de confianza [0.35, 0.49] viene de perturbar ligeramente los
  datos de entrada 30 veces y ver cuánto varía la probabilidad de subida —
  es una medida de qué tan sensible es la predicción a pequeños cambios,
  no una garantía estadística formal.

---

## 6. Cómo funciona el backtesting

El backtest corre la misma lógica de decisión que usaría en producción,
pero sobre datos históricos ya conocidos, con tres reglas fijas:

1. **Solo opera si el modelo tiene un margen de confianza mínimo** entre el
   escenario dominante y el resto (configurable, por defecto 10%). Nunca
   opera si el escenario dominante es "lateral".
2. **La gestión de riesgo es la misma que usaría en operación real**
   (`RiskEngine`): stop loss, take profit, riesgo máximo por operación,
   riesgo diario máximo, drawdown máximo — configurables por perfil de riesgo.
3. **Las métricas se calculan de forma estándar** (Sharpe, Sortino, Calmar,
   profit factor, win rate, expectancy, CAGR, drawdown máximo), para poder
   comparar estrategias de forma objetiva.

**Limitación honesta:** el backtest no modela slippage real, liquidez de
mercado, ni eventos extremos no presentes en los datos históricos usados.
Un buen resultado de backtest es una condición necesaria, no suficiente,
para confiar en una estrategia.

---

## 7. Qué significa "modelo campeón" y por qué importa

Ningún modelo se usa para predecir en producción solo porque "se ve bien".
El diseño (Fase 6 del proyecto) exige que un modelo supere:

- **Walk-forward validation**: se entrena y valida en múltiples ventanas de
  tiempo consecutivas, nunca usando el futuro para predecir el pasado.
- **Detección de sobreajuste**: se compara el desempeño en entrenamiento
  contra validación; una brecha grande descalifica al modelo.
- **Estabilidad entre folds**: si el modelo funciona bien en un periodo y
  mal en otro, se considera inestable y no se promueve.

Si ningún modelo cumple estos criterios, el sistema **no promueve un
campeón** — es preferible no predecir a predecir con algo no validado.

---

## 8. Estado actual de esta implementación (para que sepas qué es real)

| Componente | Estado |
|---|---|
| Feature engineering (indicadores técnicos) | ✅ Real, calculado matemáticamente |
| 7 modelos (XGBoost/LightGBM/CatBoost/RF/LSTM/GRU/Transformer) | ✅ Implementados, probados |
| Ensembles (Voting/Stacking) | ✅ Implementados, con protección explícita contra fuga de información en Stacking (meta-modelo entrenado sobre probabilidades out-of-fold) |
| Predicción probabilística + SHAP + intervalo de confianza | ✅ Funcional end-to-end |
| Walk-forward validation + detección de overfitting + selección automática de campeón | ✅ Conectado (`TrainMultiModelUseCase`) — rechaza explícitamente si ningún modelo pasa el criterio |
| Backtesting (Backtrader + gestión de riesgo + métricas) | ✅ Funcional, probado |
| Datos reales de mercado (yfinance) | ✅ Adapter implementado |
| Persistencia en Postgres | ✅ Metadata de modelos y predicciones persisten realmente (probado con Postgres real, sobrevive a instancias nuevas del repositorio) |
| Artefactos de modelo (pesos entrenados) en MLflow | ⚙️ Aún en cache de proceso — el `mlflow_run_id` ya se guarda en Postgres, listo para esa integración |
| Paper trading | ✅ Motor de simulación barra-a-barra, mismo `RiskEngine` que backtesting, ciclo de vida completo (start/stop) probado |
| Orquestación en producción (Celery, WebSockets en vivo) | ⚙️ Diseñado, no implementado — hoy se invoca de forma síncrona/directa |

**Nota honesta sobre Postgres:** la metadata (qué modelo es campeón, sus métricas de validación) y las predicciones sí persisten de verdad — verificado con consultas SQL directas, no solo con el código de la aplicación. Lo que todavía no sobrevive un reinicio del proceso es el objeto del modelo entrenado en sí (sus pesos); eso requiere conectar MLflow como registro de artefactos, que es la pieza más directa que falta.

---

## 9. Principios que el sistema no negocia

1. Ninguna predicción se expresa como señal binaria — siempre distribución
   de probabilidad + intervalo de confianza.
2. No se predice sin un modelo válido, ni con datos desactualizados.
3. Un modelo solo es "campeón" si supera walk-forward validation, nunca por
   comparación relativa únicamente.
4. Todo resultado de backtest incluye disclaimer no descartable.
5. No hay integración con brokers reales ni ejecución de órdenes — el
   alcance se detiene en simulación, por diseño, no por limitación técnica.

---

## 10. Preguntas frecuentes

**¿Puedo confiar en las probabilidades que da el modelo?**
Son una estimación basada en patrones históricos, con toda la incertidumbre
que eso implica. Trátalas como un insumo más para tu análisis, no como una
verdad. El `low_confidence_warning` y el intervalo de confianza existen
precisamente para que puedas calibrar cuánto peso darles.

**¿Por qué a veces la accuracy es cercana al azar (~33%)?**
Porque en mercados eficientes, o sobre datos sintéticos sin señal real, no
hay patrón que aprender — y el sistema no lo inventa. Una accuracy baja no
es un bug: es información honesta sobre los límites de lo predecible.

**¿Qué modelo debería usar?**
Ninguno por defecto. Entrena varios sobre tus datos reales, compara sus
métricas de validación (no solo accuracy — mira log loss, estabilidad entre
folds), y deja que el criterio de walk-forward decida.

**¿Esto reemplaza mi propio juicio como trader/analista?**
No. Es una herramienta de investigación para complementar el análisis, no
para sustituirlo.
