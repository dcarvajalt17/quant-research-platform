import numpy as np
import pandas as pd
import pytest

from infrastructure.ml_models.ensemble.stacking_ensemble import StackingEnsembleModel
from infrastructure.ml_models.ensemble.voting_ensemble import VotingEnsembleModel
from infrastructure.ml_models.tree_based.random_forest_model import RandomForestModel
from infrastructure.ml_models.tree_based.xgboost_model import XGBoostModel


def _make_dataset(n_rows: int = 300, seed: int = 5):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        rng.normal(size=(n_rows, 4)), columns=[f"f{i}" for i in range(4)]
    )
    score = X["f0"] * 1.2 - X["f1"] * 0.7
    y = pd.Series(1, index=X.index)
    y[score > 0.5] = 2
    y[score < -0.5] = 0
    return X, y


def _fitted_base_models(X, y) -> list:
    m1 = XGBoostModel()
    m1.fit(X, y)
    m2 = RandomForestModel()
    m2.fit(X, y)
    return [m1, m2]


class TestVotingEnsembleModel:
    def test_rejects_empty_base_models(self):
        with pytest.raises(ValueError, match="al menos un modelo"):
            VotingEnsembleModel(base_models=[])

    def test_rejects_weights_not_summing_to_one(self):
        X, y = _make_dataset()
        models = _fitted_base_models(X, y)
        with pytest.raises(ValueError, match="deben sumar 1.0"):
            VotingEnsembleModel(base_models=models, weights=[0.3, 0.3])

    def test_rejects_mismatched_weights_length(self):
        X, y = _make_dataset()
        models = _fitted_base_models(X, y)
        with pytest.raises(ValueError, match="misma longitud"):
            VotingEnsembleModel(base_models=models, weights=[0.3, 0.3, 0.4])

    def test_fit_requires_base_models_already_fitted(self):
        unfitted = [XGBoostModel(), RandomForestModel()]
        ensemble = VotingEnsembleModel(base_models=unfitted)
        with pytest.raises(RuntimeError, match="no reentrena"):
            ensemble.fit(pd.DataFrame(), pd.Series())

    def test_predict_proba_raw_is_weighted_average(self):
        X, y = _make_dataset()
        models = _fitted_base_models(X, y)
        ensemble = VotingEnsembleModel(base_models=models, weights=[0.7, 0.3])
        ensemble.fit(X, y)

        probs = ensemble.predict_proba_raw(X)
        expected = models[0].predict_proba_raw(X) * 0.7 + models[1].predict_proba_raw(X) * 0.3
        assert np.allclose(probs, expected)
        assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-4)

    def test_explain_combines_base_model_importances(self):
        X, y = _make_dataset()
        models = _fitted_base_models(X, y)
        ensemble = VotingEnsembleModel(base_models=models)
        ensemble.fit(X, y)

        importances = ensemble.explain(X.tail(1))
        assert isinstance(importances, dict)
        assert len(importances) > 0


class TestStackingEnsembleModel:
    def test_build_meta_features_from_raw_has_expected_shape(self):
        X, y = _make_dataset()
        models = _fitted_base_models(X, y)
        ensemble = StackingEnsembleModel(base_models=models)

        meta_X = ensemble.build_meta_features_from_raw(X)
        # 2 modelos base x 3 probabilidades cada uno = 6 columnas
        assert meta_X.shape == (len(X), 6)
        assert set(meta_X.columns) == {
            "model_0_down", "model_0_sideways", "model_0_up",
            "model_1_down", "model_1_sideways", "model_1_up",
        }

    def test_fit_and_predict_on_meta_features(self):
        X, y = _make_dataset()
        models = _fitted_base_models(X, y)
        ensemble = StackingEnsembleModel(base_models=models)

        meta_X = ensemble.build_meta_features_from_raw(X)
        ensemble.fit(meta_X, y)

        probs = ensemble.predict_proba_raw(meta_X)
        assert probs.shape == (len(X), 3)
        assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-4)

    def test_meta_features_come_from_base_models_not_raw_features(self):
        """Verifica que build_meta_features_from_raw() efectivamente
        transforma las features originales en probabilidades de los
        modelos base, y no simplemente las devuelve sin cambios —
        la garantía estructural contra fuga de información depende de
        que el meta-modelo SOLO vea probabilidades, nunca las features
        crudas directamente."""
        X, y = _make_dataset()
        models = _fitted_base_models(X, y)
        ensemble = StackingEnsembleModel(base_models=models)

        meta_X = ensemble.build_meta_features_from_raw(X)
        assert set(meta_X.columns).isdisjoint(set(X.columns))
        assert (meta_X.values >= 0).all() and (meta_X.values <= 1).all()
