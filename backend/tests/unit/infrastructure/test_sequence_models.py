import numpy as np
import pandas as pd
import pytest

from infrastructure.ml_models.deep_learning.gru_model import GRUModel
from infrastructure.ml_models.deep_learning.lstm_model import LSTMModel
from infrastructure.ml_models.deep_learning.transformer_model import TransformerModel

# sequence_length pequeño y pocas épocas: estos tests validan CORRECTITUD
# del contrato (shapes, rangos, que aprende), no la calidad final del
# modelo — entrenar de verdad con hiperparámetros de producción sería
# demasiado lento para un test unitario.
FAST_HYPERPARAMETERS = {"epochs": 5, "batch_size": 16, "lr": 5e-3}
SEQUENCE_LENGTH = 10


def _make_synthetic_dataset(n_rows: int = 200, n_features: int = 4, seed: int = 11):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n_rows, freq="h")
    X = pd.DataFrame(
        rng.normal(size=(n_rows, n_features)),
        columns=[f"feature_{i}" for i in range(n_features)],
        index=dates,
    )
    score = X["feature_0"] * 1.5 - X["feature_1"] * 0.8
    y = pd.Series(1, index=X.index)
    y[score > 0.5] = 2
    y[score < -0.5] = 0
    return X, y


def _make_model(model_class):
    if model_class is TransformerModel:
        params = {**FAST_HYPERPARAMETERS, "d_model": 16, "num_heads": 2, "num_encoder_layers": 1}
    else:
        params = {**FAST_HYPERPARAMETERS, "hidden_size": 16, "num_layers": 1}
    return model_class(hyperparameters=params, sequence_length=SEQUENCE_LENGTH)


MODEL_CLASSES = [LSTMModel, GRUModel, TransformerModel]


@pytest.mark.parametrize("model_class", MODEL_CLASSES, ids=[c.__name__ for c in MODEL_CLASSES])
class TestSequenceModelsContract:
    """Todos los modelos secuenciales deben cumplir el mismo contrato
    BaseModel que los modelos de árboles, para poder participar en el
    mismo pipeline de entrenamiento/evaluación/ensemble sin caso especial.
    """

    def test_raises_before_fit(self, model_class):
        model = _make_model(model_class)
        X, _ = _make_synthetic_dataset(n_rows=SEQUENCE_LENGTH + 5)
        with pytest.raises(RuntimeError, match="no ha sido entrenado"):
            model.predict_proba(X)

    def test_fit_returns_self_and_marks_fitted(self, model_class):
        model = _make_model(model_class)
        X, y = _make_synthetic_dataset()
        result = model.fit(X, y)
        assert result is model
        assert model._is_fitted is True

    def test_predict_proba_raw_shape_and_range(self, model_class):
        model = _make_model(model_class)
        X, y = _make_synthetic_dataset()
        model.fit(X, y)
        probs = model.predict_proba_raw(X)

        expected_rows = len(X) - SEQUENCE_LENGTH + 1
        assert probs.shape == (expected_rows, 3)
        assert np.all(probs >= 0) and np.all(probs <= 1)
        assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-4)

    def test_predict_proba_returns_valid_distribution_with_confidence_interval(self, model_class):
        model = _make_model(model_class)
        X, y = _make_synthetic_dataset()
        model.fit(X, y)
        output = model.predict_proba(X, n_bootstrap=3)

        total = output.prob_up + output.prob_down + output.prob_sideways
        assert total == pytest.approx(1.0, abs=1e-3)
        assert output.ci_lower <= output.ci_upper
        assert 0.0 <= output.ci_lower <= 1.0
        assert 0.0 <= output.ci_upper <= 1.0

    def test_explain_requires_minimum_context_length(self, model_class):
        model = _make_model(model_class)
        X, y = _make_synthetic_dataset()
        model.fit(X, y)
        with pytest.raises(ValueError, match="filas de contexto"):
            model.explain(X.head(SEQUENCE_LENGTH - 1))

    def test_explain_returns_feature_importance_dict(self, model_class):
        model = _make_model(model_class)
        X, y = _make_synthetic_dataset()
        model.fit(X, y)
        importances = model.explain(X)

        assert isinstance(importances, dict)
        assert len(importances) > 0
        assert all(isinstance(v, float) for v in importances.values())
        assert set(importances.keys()).issubset(set(X.columns))

    def test_insufficient_rows_for_sequence_raises(self, model_class):
        model = _make_model(model_class)
        X, y = _make_synthetic_dataset(n_rows=SEQUENCE_LENGTH - 1)
        with pytest.raises(ValueError, match="secuencia"):
            model.fit(X, y)
