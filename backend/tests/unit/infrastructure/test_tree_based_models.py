import numpy as np
import pandas as pd
import pytest

from infrastructure.ml_models.tree_based.catboost_model import CatBoostModel
from infrastructure.ml_models.tree_based.lightgbm_model import LightGBMModel
from infrastructure.ml_models.tree_based.random_forest_model import RandomForestModel
from infrastructure.ml_models.tree_based.xgboost_model import XGBoostModel


def _make_synthetic_dataset(n_rows: int = 300, n_features: int = 6, seed: int = 7):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        rng.normal(size=(n_rows, n_features)),
        columns=[f"feature_{i}" for i in range(n_features)],
    )
    # etiqueta con relación real a feature_0 y feature_1, para que el modelo
    # tenga algo genuino que aprender (no ruido puro)
    score = X["feature_0"] * 1.5 - X["feature_1"] * 0.8
    y = pd.Series(1, index=X.index)  # sideways por defecto
    y[score > 0.5] = 2  # up
    y[score < -0.5] = 0  # down
    return X, y


MODEL_CLASSES = [XGBoostModel, LightGBMModel, CatBoostModel, RandomForestModel]


@pytest.mark.parametrize("model_class", MODEL_CLASSES, ids=[c.__name__ for c in MODEL_CLASSES])
class TestTreeBasedModelsContract:
    """Todos los modelos de árboles deben cumplir exactamente el mismo
    contrato BaseModel, para que sean intercambiables dentro del ensemble
    (VotingEnsembleModel / StackingEnsembleModel) sin ningún caso especial.
    """

    def test_raises_before_fit(self, model_class):
        model = model_class()
        X, _ = _make_synthetic_dataset(n_rows=10)
        with pytest.raises(RuntimeError, match="no ha sido entrenado"):
            model.predict_proba(X)

    def test_fit_returns_self_and_marks_fitted(self, model_class):
        model = model_class()
        X, y = _make_synthetic_dataset()
        result = model.fit(X, y)
        assert result is model
        assert model._is_fitted is True

    def test_predict_proba_raw_shape_and_range(self, model_class):
        model = model_class()
        X, y = _make_synthetic_dataset()
        model.fit(X, y)
        probs = model.predict_proba_raw(X)
        assert probs.shape == (len(X), 3)
        assert np.all(probs >= 0) and np.all(probs <= 1)
        # cada fila debe sumar 1 (es una distribución de probabilidad)
        row_sums = probs.sum(axis=1)
        assert np.allclose(row_sums, 1.0, atol=1e-4)

    def test_predict_proba_returns_valid_distribution_with_confidence_interval(self, model_class):
        model = model_class()
        X, y = _make_synthetic_dataset()
        model.fit(X, y)
        output = model.predict_proba(X, n_bootstrap=5)

        total = output.prob_up + output.prob_down + output.prob_sideways
        assert total == pytest.approx(1.0, abs=1e-3)
        assert output.ci_lower <= output.ci_upper
        assert 0.0 <= output.ci_lower <= 1.0
        assert 0.0 <= output.ci_upper <= 1.0

    def test_explain_returns_feature_importance_dict(self, model_class):
        model = model_class()
        X, y = _make_synthetic_dataset()
        model.fit(X, y)
        importances = model.explain(X.tail(1))

        assert isinstance(importances, dict)
        assert len(importances) > 0
        assert all(isinstance(v, float) for v in importances.values())
        assert set(importances.keys()).issubset(set(X.columns))

    def test_model_learns_the_underlying_signal(self, model_class):
        """No es un smoke test trivial: verifica que el modelo realmente
        aprende la relación conocida entre feature_0/feature_1 y la etiqueta,
        prediciendo con exactitud razonable sobre el propio set de entrenamiento."""
        model = model_class()
        X, y = _make_synthetic_dataset(n_rows=500)
        model.fit(X, y)
        probs = model.predict_proba_raw(X)
        predicted_classes = probs.argmax(axis=1)
        accuracy = (predicted_classes == y.values).mean()
        assert accuracy > 0.6, f"{model_class.__name__} no superó accuracy mínima: {accuracy:.2f}"
