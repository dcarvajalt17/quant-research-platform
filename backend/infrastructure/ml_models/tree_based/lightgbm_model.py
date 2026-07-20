from __future__ import annotations

import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier

from infrastructure.ml_models.base_model import BaseModel

DEFAULT_HYPERPARAMETERS = {
    "max_depth": -1,
    "num_leaves": 31,
    "learning_rate": 0.05,
    "n_estimators": 300,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "min_child_samples": 20,
}


class LightGBMModel(BaseModel):
    """Clasificador multiclase (down=0, sideways=1, up=2) sobre LightGBM.

    Frente a XGBoost, LightGBM crece los árboles por hoja (leaf-wise) en vez
    de por nivel, lo que suele ser más rápido y a veces más preciso en
    datasets tabulares medianos/grandes, a costa de mayor riesgo de
    sobreajuste si `num_leaves` no se controla — por eso el walk-forward
    validation (Fase 6) es especialmente importante para este modelo.
    """

    def __init__(self, hyperparameters: dict | None = None) -> None:
        params = {**DEFAULT_HYPERPARAMETERS, **(hyperparameters or {})}
        super().__init__(params)
        self._model = LGBMClassifier(
            objective="multiclass",
            num_class=3,
            random_state=42,
            verbosity=-1,
            **params,
        )
        self._explainer: shap.TreeExplainer | None = None

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "LightGBMModel":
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
