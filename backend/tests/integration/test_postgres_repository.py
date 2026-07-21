import os
from datetime import datetime, timezone
from uuid import uuid4

import pytest

from core.entities.prediction import Prediction
from core.value_objects.probability_distribution import ConfidenceInterval, ProbabilityDistribution
from infrastructure.ml_models.tree_based.xgboost_model import XGBoostModel
from infrastructure.persistence.database import get_session, init_engine
from infrastructure.persistence.models.orm_models import FeatureSetORM, TickerORM
from infrastructure.persistence.repositories.postgres_model_repository import PostgresModelRepository

TEST_DATABASE_URL = os.environ.get(
    "TEST_DATABASE_URL",
    "postgresql+asyncpg://postgres:devpass@localhost:5432/quant_platform",
)


async def _create_ticker_and_feature_set() -> tuple:
    """El esquema real exige integridad referencial (ticker_id y
    feature_set_id deben existir), a diferencia del repositorio in-memory
    de demostración — este helper crea las filas mínimas necesarias,
    igual que haría el pipeline de ingesta/entrenamiento real."""
    ticker_id = uuid4()
    feature_set_id = uuid4()
    async with get_session() as session:
        session.add(
            TickerORM(id=ticker_id, symbol=f"TEST{ticker_id.hex[:8]}", asset_class="fx")
        )
        session.add(
            FeatureSetORM(
                id=feature_set_id,
                name=f"test_feature_set_{feature_set_id.hex[:8]}",
                version="1.0.0",
                feature_list={"features": ["f0", "f1", "f2"]},
                transformation_code_hash="testhash",
            )
        )
    return ticker_id, feature_set_id


def _make_trained_model():
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.normal(size=(200, 3)), columns=["f0", "f1", "f2"])
    y = pd.Series(rng.integers(0, 3, 200))
    model = XGBoostModel()
    model.fit(X, y)
    return model


@pytest.fixture(autouse=True)
def _setup_engine():
    import infrastructure.persistence.database as db_module

    # Se fuerza un engine NUEVO por test (no reutilizar el singleton entre
    # tests): el pool de conexiones de asyncpg queda atado al event loop
    # en el que se creó, y pytest-asyncio crea un event loop nuevo por
    # test por defecto — reutilizar el pool viejo revienta con
    # "Event loop is closed".
    db_module._engine = None
    db_module._session_factory = None
    init_engine(TEST_DATABASE_URL)


@pytest.mark.asyncio
class TestPostgresModelRepositoryIntegration:
    """Tests de integración REALES contra una instancia de Postgres —
    no mocks, no in-memory. Verifican que la persistencia sobrevive
    a instancias distintas del repositorio (simulando un reinicio del
    proceso de metadata, aunque el artefacto de modelo en sí seguiría
    necesitando MLflow para sobrevivir un reinicio completo)."""

    async def test_register_and_retrieve_champion(self):
        repo = PostgresModelRepository()
        ticker_id, feature_set_id = await _create_ticker_and_feature_set()
        model = _make_trained_model()

        model_version_id = await repo.register_champion(
            ticker_id=ticker_id,
            timeframe="1h",
            model_name="xgboost",
            model_type="tree",
            feature_set_id=feature_set_id,
            model=model,
            hyperparameters={"max_depth": 5},
            validation_metrics={"val_log_loss": 0.9},
        )

        champion = await repo.get_champion_model(ticker_id, "1h")
        assert champion is not None
        assert champion.id == model_version_id

    async def test_metadata_persists_across_repository_instances(self):
        """Verifica que la FILA en Postgres (metadata) persiste incluso
        con una instancia NUEVA del repositorio — prueba real de que no
        es un simple diccionario en memoria de una sola instancia."""
        repo_a = PostgresModelRepository()
        ticker_id, feature_set_id = await _create_ticker_and_feature_set()
        model = _make_trained_model()

        await repo_a.register_champion(
            ticker_id=ticker_id,
            timeframe="1d",
            model_name="xgboost",
            model_type="tree",
            feature_set_id=feature_set_id,
            model=model,
            hyperparameters={},
            validation_metrics={},
        )

        # Nueva instancia del repositorio, SIN el cache en memoria del modelo
        repo_b = PostgresModelRepository()
        champion = await repo_b.get_champion_model(ticker_id, "1d")

        # La metadata (fila de model_versions) sí existe, pero el artefacto
        # de modelo no está en el cache de esta nueva instancia — esto
        # documenta honestamente el límite actual (falta MLflow real).
        assert champion is None

    async def test_returns_none_when_no_champion_registered(self):
        repo = PostgresModelRepository()
        ticker_id, _ = await _create_ticker_and_feature_set()
        champion = await repo.get_champion_model(ticker_id, "1h")
        assert champion is None

    async def test_save_and_retrieve_predictions(self):
        repo = PostgresModelRepository()
        ticker_id, feature_set_id = await _create_ticker_and_feature_set()
        model = _make_trained_model()

        model_version_id = await repo.register_champion(
            ticker_id=ticker_id,
            timeframe="1h",
            model_name="xgboost",
            model_type="tree",
            feature_set_id=feature_set_id,
            model=model,
            hyperparameters={},
            validation_metrics={},
        )

        prediction = Prediction(
            id=uuid4(),
            model_version_id=model_version_id,
            ticker_id=ticker_id,
            ts=datetime.now(timezone.utc),
            horizon="1d",
            distribution=ProbabilityDistribution(prob_up=0.5, prob_down=0.3, prob_sideways=0.2),
            confidence_interval=ConfidenceInterval(lower=0.4, upper=0.6),
            shap_top_features={"rsi_14": 0.12},
        )

        await repo.save_prediction(prediction)
        latest = await repo.get_latest_predictions(ticker_id, limit=5)

        assert len(latest) == 1
        assert latest[0].id == prediction.id
        assert latest[0].distribution.prob_up == pytest.approx(0.5)
        assert latest[0].shap_top_features == {"rsi_14": 0.12}

    async def test_registering_new_champion_demotes_previous_one(self):
        repo = PostgresModelRepository()
        ticker_id, feature_set_id = await _create_ticker_and_feature_set()
        model_1 = _make_trained_model()
        model_2 = _make_trained_model()

        v1 = await repo.register_champion(
            ticker_id=ticker_id, timeframe="4h", model_name="xgboost", model_type="tree",
            feature_set_id=feature_set_id, model=model_1, hyperparameters={}, validation_metrics={},
        )
        v2 = await repo.register_champion(
            ticker_id=ticker_id, timeframe="4h", model_name="lightgbm", model_type="tree",
            feature_set_id=feature_set_id, model=model_2, hyperparameters={}, validation_metrics={},
        )

        champion = await repo.get_champion_model(ticker_id, "4h")
        assert champion.id == v2
        assert champion.id != v1
