from __future__ import annotations

import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier

from infrastructure.ml_models.base_model import BaseModel

DEFAULT_HYPERPARAMETERS = {
    "n_estimators": 400,
    "max_depth": 8,
    "min_samples_leaf": 10,
    "max_features": "sqrt",
    "class_weight": "balanced",
}


class RandomForestModel(BaseModel):
    """Clasificador multiclase (down=0, sideways=1, up=2) sobre Random Forest.

    Sirve como baseline robusto de referencia frente a los modelos de
    boosting (XGBoost/LightGBM/CatBoost): al promediar árboles
    independientes entrenados sobre bootstrap, suele ser más conservador
    y menos propenso a sobreajuste agresivo, útil como punto de
    comparación en el reporte de `TrainMultiModelUseCase` (Fase 6).
    """

    def __init__(self, hyperparameters: dict | None = None) -> None:
        params = {**DEFAULT_HYPERPARAMETERS, **(hyperparameters or {})}
        super().__init__(params)
        self._model = RandomForestClassifier(
            random_state=42,
            n_jobs=-1,
            **params,
        )
        self._explainer: shap.TreeExplainer | None = None

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "RandomForestModel":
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
