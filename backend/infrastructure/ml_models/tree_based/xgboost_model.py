from __future__ import annotations

import numpy as np
import pandas as pd
import shap
import xgboost as xgb

from infrastructure.ml_models.base_model import BaseModel

DEFAULT_HYPERPARAMETERS = {
    "max_depth": 5,
    "learning_rate": 0.05,
    "n_estimators": 300,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
}


class XGBoostModel(BaseModel):
    """Clasificador multiclase (down=0, sideways=1, up=2) sobre XGBoost,
    con explicabilidad SHAP nativa vía TreeExplainer."""

    def __init__(self, hyperparameters: dict | None = None) -> None:
        params = {**DEFAULT_HYPERPARAMETERS, **(hyperparameters or {})}
        super().__init__(params)
        self._model = xgb.XGBClassifier(
            objective="multi:softprob",
            num_class=3,
            eval_metric="mlogloss",
            random_state=42,
            **params,
        )
        self._explainer: shap.TreeExplainer | None = None

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "XGBoostModel":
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
            stacked = np.abs(shap_values).mean(axis=(0, -1)) if shap_values.ndim == 3 else np.abs(shap_values).mean(axis=0)
        importance = pd.Series(stacked, index=X.columns)
        return importance.nlargest(10).to_dict()
