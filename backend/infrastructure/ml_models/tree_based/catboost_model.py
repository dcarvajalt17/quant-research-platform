from __future__ import annotations

import numpy as np
import pandas as pd
import shap
from catboost import CatBoostClassifier

from infrastructure.ml_models.base_model import BaseModel

DEFAULT_HYPERPARAMETERS = {
    "depth": 6,
    "learning_rate": 0.05,
    "iterations": 300,
    "l2_leaf_reg": 3.0,
    "bagging_temperature": 1.0,
}


class CatBoostModel(BaseModel):
    """Clasificador multiclase (down=0, sideways=1, up=2) sobre CatBoost.

    Ventaja frente a XGBoost/LightGBM: manejo nativo de overfitting vía
    `bagging_temperature` y crecimiento simétrico de árboles (oblivious
    trees), lo que suele darle mayor estabilidad entre folds de
    walk-forward a costa de algo de velocidad de entrenamiento.
    """

    def __init__(self, hyperparameters: dict | None = None) -> None:
        params = {**DEFAULT_HYPERPARAMETERS, **(hyperparameters or {})}
        super().__init__(params)
        self._model = CatBoostClassifier(
            loss_function="MultiClass",
            classes_count=3,
            random_seed=42,
            verbose=False,
            **params,
        )
        self._explainer: shap.TreeExplainer | None = None

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "CatBoostModel":
        self._model.fit(X_train, y_train)
        self._explainer = shap.TreeExplainer(self._model)
        self._is_fitted = True
        return self

    def predict_proba_raw(self, X: pd.DataFrame) -> np.ndarray:
        return self._model.predict_proba(X)

    def explain(self, X: pd.DataFrame) -> dict[str, float]:
        if self._explainer is None:
            raise RuntimeError("Modelo no entrenado, no hay explainer disponible")
        shap_values = self._explainer.shap_values(X)
        if isinstance(shap_values, list):
            stacked = np.abs(np.array(shap_values)).mean(axis=(0, 1))
        else:
            stacked = (
                np.abs(shap_values).mean(axis=(0, -1))
                if shap_values.ndim == 3
                else np.abs(shap_values).mean(axis=0)
            )
        importance = pd.Series(stacked, index=X.columns)
        return importance.nlargest(10).to_dict()
