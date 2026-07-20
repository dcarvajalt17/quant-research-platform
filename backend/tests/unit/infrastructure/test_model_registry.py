import pytest

from infrastructure.ml_models.model_registry import (
    TREE_BASED_MODEL_REGISTRY,
    resolve_tree_based_model,
)
from infrastructure.ml_models.tree_based.xgboost_model import XGBoostModel


class TestModelRegistry:
    def test_all_four_tree_models_registered(self):
        assert set(TREE_BASED_MODEL_REGISTRY.keys()) == {
            "xgboost",
            "lightgbm",
            "catboost",
            "random_forest",
        }

    def test_resolve_known_model(self):
        assert resolve_tree_based_model("xgboost") is XGBoostModel

    def test_resolve_unknown_model_raises_with_helpful_message(self):
        with pytest.raises(KeyError, match="desconocido"):
            resolve_tree_based_model("neural_prophet")
