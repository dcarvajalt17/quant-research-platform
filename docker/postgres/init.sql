-- ============================================================
-- Quant Research Platform - esquema inicial
-- Se ejecuta automáticamente al crear el contenedor de Postgres
-- ============================================================

CREATE EXTENSION IF NOT EXISTS timescaledb;
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- ============================================================
-- CATÁLOGO: TICKERS / INSTRUMENTOS
-- ============================================================
CREATE TABLE tickers (
    id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    symbol          VARCHAR(20) NOT NULL UNIQUE,
    name            VARCHAR(200),
    asset_class     VARCHAR(30) NOT NULL,
    exchange        VARCHAR(50),
    timezone        VARCHAR(50) NOT NULL DEFAULT 'UTC',
    is_active       BOOLEAN NOT NULL DEFAULT TRUE,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- ============================================================
-- OHLCV (hypertable)
-- ============================================================
CREATE TABLE ohlcv_bars (
    ticker_id       UUID NOT NULL REFERENCES tickers(id),
    timeframe       VARCHAR(10) NOT NULL,
    ts              TIMESTAMPTZ NOT NULL,
    open            NUMERIC(18,6) NOT NULL,
    high            NUMERIC(18,6) NOT NULL,
    low             NUMERIC(18,6) NOT NULL,
    close           NUMERIC(18,6) NOT NULL,
    volume          NUMERIC(20,4) NOT NULL,
    source          VARCHAR(50) NOT NULL,
    ingested_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (ticker_id, timeframe, ts)
);
SELECT create_hypertable('ohlcv_bars', 'ts', chunk_time_interval => INTERVAL '7 days');
CREATE INDEX idx_ohlcv_ticker_tf ON ohlcv_bars (ticker_id, timeframe, ts DESC);

-- ============================================================
-- CALENDARIO ECONÓMICO
-- ============================================================
CREATE TABLE economic_events (
    id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    event_name      VARCHAR(200) NOT NULL,
    country         VARCHAR(10) NOT NULL,
    impact_level    VARCHAR(10) NOT NULL,
    scheduled_at    TIMESTAMPTZ NOT NULL,
    actual_value    NUMERIC(18,6),
    forecast_value  NUMERIC(18,6),
    previous_value  NUMERIC(18,6),
    source          VARCHAR(50) NOT NULL
);
CREATE INDEX idx_econ_events_time ON economic_events (scheduled_at);

-- ============================================================
-- SENTIMIENTO DE NOTICIAS (hypertable)
-- ============================================================
CREATE TABLE news_sentiment (
    id              UUID NOT NULL DEFAULT uuid_generate_v4(),
    ticker_id       UUID REFERENCES tickers(id),
    ts              TIMESTAMPTZ NOT NULL,
    headline        TEXT NOT NULL,
    source          VARCHAR(100) NOT NULL,
    url             TEXT,
    sentiment_score NUMERIC(5,4) NOT NULL,
    sentiment_model VARCHAR(50) NOT NULL,
    relevance_score NUMERIC(5,4),
    PRIMARY KEY (id, ts)
);
SELECT create_hypertable('news_sentiment', 'ts', chunk_time_interval => INTERVAL '7 days');
CREATE INDEX idx_news_ticker_time ON news_sentiment (ticker_id, ts DESC);

-- ============================================================
-- FEATURE SETS Y VALORES VERSIONADOS
-- ============================================================
CREATE TABLE feature_sets (
    id                          UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    name                        VARCHAR(100) NOT NULL,
    version                     VARCHAR(20) NOT NULL,
    feature_list                JSONB NOT NULL,
    transformation_code_hash    VARCHAR(64) NOT NULL,
    created_at                  TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (name, version)
);

CREATE TABLE feature_values (
    ticker_id       UUID NOT NULL REFERENCES tickers(id),
    feature_set_id  UUID NOT NULL REFERENCES feature_sets(id),
    timeframe       VARCHAR(10) NOT NULL,
    ts              TIMESTAMPTZ NOT NULL,
    features        JSONB NOT NULL,
    PRIMARY KEY (ticker_id, feature_set_id, timeframe, ts)
);
SELECT create_hypertable('feature_values', 'ts', chunk_time_interval => INTERVAL '7 days');

-- ============================================================
-- MODELOS Y EXPERIMENTOS
-- ============================================================
CREATE TABLE model_versions (
    id                  UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    model_name          VARCHAR(100) NOT NULL,
    model_type          VARCHAR(30) NOT NULL,
    ticker_id           UUID REFERENCES tickers(id),
    timeframe           VARCHAR(10) NOT NULL,
    feature_set_id      UUID NOT NULL REFERENCES feature_sets(id),
    mlflow_run_id       VARCHAR(100) NOT NULL UNIQUE,
    hyperparameters     JSONB NOT NULL,
    training_start      TIMESTAMPTZ NOT NULL,
    training_end        TIMESTAMPTZ NOT NULL,
    validation_method   VARCHAR(30) NOT NULL,
    validation_metrics   JSONB NOT NULL,
    overfitting_flag     BOOLEAN NOT NULL DEFAULT FALSE,
    is_champion          BOOLEAN NOT NULL DEFAULT FALSE,
    status                VARCHAR(20) NOT NULL DEFAULT 'trained',
    created_at            TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX idx_model_champion ON model_versions (ticker_id, timeframe, is_champion);
CREATE UNIQUE INDEX idx_one_champion_per_ticker_tf
    ON model_versions (ticker_id, timeframe)
    WHERE is_champion = TRUE;

CREATE TABLE ensemble_components (
    ensemble_model_id   UUID NOT NULL REFERENCES model_versions(id),
    component_model_id  UUID NOT NULL REFERENCES model_versions(id),
    weight               NUMERIC(6,5),
    PRIMARY KEY (ensemble_model_id, component_model_id)
);

CREATE TABLE drift_reports (
    id                  UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    model_version_id    UUID NOT NULL REFERENCES model_versions(id),
    ts                  TIMESTAMPTZ NOT NULL DEFAULT now(),
    drift_method        VARCHAR(50) NOT NULL,
    drift_score         NUMERIC(10,6) NOT NULL,
    is_drift_detected   BOOLEAN NOT NULL,
    details              JSONB
);

-- ============================================================
-- PREDICCIONES (hypertable) - siempre probabilísticas
-- ============================================================
CREATE TABLE predictions (
    id                  UUID NOT NULL DEFAULT uuid_generate_v4(),
    model_version_id    UUID NOT NULL REFERENCES model_versions(id),
    ticker_id           UUID NOT NULL REFERENCES tickers(id),
    ts                  TIMESTAMPTZ NOT NULL,
    horizon             VARCHAR(10) NOT NULL,
    prob_up             NUMERIC(5,4) NOT NULL CHECK (prob_up BETWEEN 0 AND 1),
    prob_down           NUMERIC(5,4) NOT NULL CHECK (prob_down BETWEEN 0 AND 1),
    prob_sideways       NUMERIC(5,4) NOT NULL CHECK (prob_sideways BETWEEN 0 AND 1),
    confidence_interval  JSONB NOT NULL,
    shap_values          JSONB,
    CONSTRAINT probs_sum_check CHECK (ABS((prob_up + prob_down + prob_sideways) - 1.0) < 0.01),
    PRIMARY KEY (id, ts)
);
SELECT create_hypertable('predictions', 'ts', chunk_time_interval => INTERVAL '7 days');
CREATE INDEX idx_predictions_latest ON predictions (model_version_id, ts DESC);

-- ============================================================
-- PERFILES DE RIESGO
-- ============================================================
CREATE TABLE risk_profiles (
    id                      UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    name                    VARCHAR(100) NOT NULL,
    stop_loss_pct           NUMERIC(6,4),
    take_profit_pct         NUMERIC(6,4),
    trailing_stop_pct       NUMERIC(6,4),
    max_risk_per_trade_pct  NUMERIC(6,4) NOT NULL,
    max_daily_risk_pct      NUMERIC(6,4) NOT NULL,
    max_drawdown_pct        NUMERIC(6,4) NOT NULL,
    position_sizing_method  VARCHAR(30) NOT NULL,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- ============================================================
-- BACKTESTING
-- ============================================================
CREATE TABLE backtest_runs (
    id                  UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    model_version_id    UUID NOT NULL REFERENCES model_versions(id),
    risk_profile_id     UUID NOT NULL REFERENCES risk_profiles(id),
    ticker_id           UUID NOT NULL REFERENCES tickers(id),
    engine              VARCHAR(30) NOT NULL,
    period_start        TIMESTAMPTZ NOT NULL,
    period_end          TIMESTAMPTZ NOT NULL,
    initial_capital      NUMERIC(18,2) NOT NULL,
    status               VARCHAR(20) NOT NULL DEFAULT 'running',
    created_at            TIMESTAMPTZ NOT NULL DEFAULT now(),
    completed_at          TIMESTAMPTZ
);

CREATE TABLE backtest_metrics (
    backtest_run_id     UUID PRIMARY KEY REFERENCES backtest_runs(id),
    profit_factor        NUMERIC(10,4),
    sharpe_ratio          NUMERIC(10,4),
    sortino_ratio          NUMERIC(10,4),
    calmar_ratio            NUMERIC(10,4),
    max_drawdown_pct         NUMERIC(6,4),
    cagr_pct                  NUMERIC(6,4),
    win_rate_pct               NUMERIC(6,4),
    expectancy                  NUMERIC(18,6),
    total_trades                  INT,
    equity_curve                   JSONB
);

CREATE TABLE backtest_trades (
    id                  UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    backtest_run_id     UUID NOT NULL REFERENCES backtest_runs(id),
    entry_ts            TIMESTAMPTZ NOT NULL,
    exit_ts             TIMESTAMPTZ,
    direction            VARCHAR(10) NOT NULL,
    entry_price           NUMERIC(18,6) NOT NULL,
    exit_price             NUMERIC(18,6),
    quantity                NUMERIC(18,6) NOT NULL,
    pnl                       NUMERIC(18,6),
    exit_reason                VARCHAR(30)
);
CREATE INDEX idx_bt_trades_run ON backtest_trades (backtest_run_id);

-- ============================================================
-- PAPER TRADING
-- ============================================================
CREATE TABLE paper_trading_sessions (
    id                  UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    model_version_id    UUID NOT NULL REFERENCES model_versions(id),
    risk_profile_id     UUID NOT NULL REFERENCES risk_profiles(id),
    ticker_id           UUID NOT NULL REFERENCES tickers(id),
    started_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    stopped_at           TIMESTAMPTZ,
    initial_capital       NUMERIC(18,2) NOT NULL,
    status                 VARCHAR(20) NOT NULL DEFAULT 'active'
);

CREATE TABLE paper_trades (
    id                  UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    session_id          UUID NOT NULL REFERENCES paper_trading_sessions(id),
    entry_ts            TIMESTAMPTZ NOT NULL,
    exit_ts             TIMESTAMPTZ,
    direction             VARCHAR(10) NOT NULL,
    entry_price            NUMERIC(18,6) NOT NULL,
    exit_price              NUMERIC(18,6),
    quantity                 NUMERIC(18,6) NOT NULL,
    pnl                        NUMERIC(18,6),
    exit_reason                 VARCHAR(30)
);

-- ============================================================
-- Seed mínimo de ejemplo (opcional, útil para desarrollo)
-- ============================================================
INSERT INTO tickers (symbol, name, asset_class, exchange, timezone)
VALUES
    ('EURUSD', 'Euro / US Dollar', 'fx', 'OTC', 'UTC'),
    ('BTCUSD', 'Bitcoin / US Dollar', 'crypto', 'OTC', 'UTC')
ON CONFLICT (symbol) DO NOTHING;
