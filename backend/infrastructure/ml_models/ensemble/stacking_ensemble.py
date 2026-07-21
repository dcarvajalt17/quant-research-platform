from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from infrastructure.ml_models.base_model import BaseModel


class StackingEnsembleModel(BaseModel):
    """Meta-modelo (regresión logística multinomial) entrenado sobre las
    probabilidades que producen los modelos base para cada observación.

    CRÍTICO para evitar fuga de información: `X_train` que se pasa a
    `fit()` aquí NO son las features originales, sino las probabilidades
    **out-of-fold** de cada modelo base (generadas durante walk-forward
    validation, ver TrainMultiModelUseCase). Si se entrenara el meta-modelo
    sobre las predicciones "in-sample" de los modelos base (es decir,
    prediciendo sobre datos que ya vieron en su propio entrenamiento), el
    meta-modelo aprendería a confiar en predicciones artificialmente
    buenas que no se van a repetir en producción.
    """

    def __init__(self, base_models: list[BaseModel], hyperparameters: dict | None = None) -> None:
        if not base_models:
            raise ValueError("StackingEnsembleModel requiere al menos un modelo base")
        super().__init__(hyperparameters or {})
        self._base_models = base_models
        self._meta_model = LogisticRegression(
            max_iter=1000, **(hyperparameters or {})
        )

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "StackingEnsembleModel":
        """X_train debe ser un DataFrame de meta-features: para cada modelo
        base, sus 3 probabilidades out-of-fold (down/sideways/up), ya
        concatenadas. Ver TrainMultiModelUseCase._build_meta_features()."""
        self._meta_model.fit(X_train, y_train)
        self._is_fitted = True
        return self

    def predict_proba_raw(self, X: pd.DataFrame) -> np.ndarray:
        """X aquí también son meta-features (no las features originales).
        Para predecir sobre datos nuevos, primero hay que pasar las
        features originales por cada modelo base y concatenar sus
        probabilidades — eso lo hace build_meta_features_from_raw()."""
        return self._meta_model.predict_proba(X)

    def build_meta_features_from_raw(self, X_raw: pd.DataFrame) -> pd.DataFrame:
        """Utilidad para inferencia real: dado un DataFrame de features
        originales, corre cada modelo base y concatena sus probabilidades
        en el mismo formato de meta-features usado en entrenamiento."""
        columns = {}
        for i, model in enumerate(self._base_models):
            probs = model.predict_proba_raw(X_raw)
            columns[f"model_{i}_down"] = probs[:, 0]
            columns[f"model_{i}_sideways"] = probs[:, 1]
            columns[f"model_{i}_up"] = probs[:, 2]
        return pd.DataFrame(columns, index=X_raw.index)

    def explain(self, X: pd.DataFrame) -> dict[str, float]:
        """Importancia de cada (modelo_base, escenario) en la decisión final
        del meta-modelo, vía magnitud de sus coeficientes de regresión
        logística. No es SHAP, pero es una explicación fiel al mecanismo
        real de un modelo lineal."""
        coefs = pd.Series(np.abs(self._meta_model.coef_).mean(axis=0), index=X.columns)
        return coefs.nlargest(10).to_dict()
