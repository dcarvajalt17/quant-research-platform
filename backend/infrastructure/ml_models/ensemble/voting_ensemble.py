from __future__ import annotations

import numpy as np
import pandas as pd

from infrastructure.ml_models.base_model import BaseModel


class VotingEnsembleModel(BaseModel):
    """Combina N modelos base ya entrenados promediando sus probabilidades
    (ponderado o uniforme). Los modelos base se entrenan de forma
    independiente ANTES de construir el ensemble — aquí no se re-entrena
    nada, solo se valida que los pesos sean consistentes, para no acoplar
    el ciclo de vida de entrenamiento del ensemble al de sus componentes.
    """

    def __init__(self, base_models: list[BaseModel], weights: list[float] | None = None) -> None:
        if not base_models:
            raise ValueError("VotingEnsembleModel requiere al menos un modelo base")
        weights = weights or [1.0 / len(base_models)] * len(base_models)
        if len(weights) != len(base_models):
            raise ValueError("weights debe tener la misma longitud que base_models")
        if abs(sum(weights) - 1.0) > 1e-6:
            raise ValueError(f"Los pesos deben sumar 1.0, suman {sum(weights)}")

        super().__init__(hyperparameters={"weights": weights})
        self._base_models = base_models
        self._weights = weights
        self._is_fitted = all(m._is_fitted for m in base_models)

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "VotingEnsembleModel":
        if not all(m._is_fitted for m in self._base_models):
            raise RuntimeError(
                "Todos los modelos base deben estar entrenados antes de construir el "
                "VotingEnsembleModel. Este ensemble no reentrena sus componentes."
            )
        self._is_fitted = True
        return self

    def predict_proba_raw(self, X: pd.DataFrame) -> np.ndarray:
        weighted_sum = None
        for model, weight in zip(self._base_models, self._weights):
            probs = model.predict_proba_raw(X)
            weighted_sum = probs * weight if weighted_sum is None else weighted_sum + probs * weight
        # Normaliza para corregir desvíos de punto flotante acumulados en
        # la suma ponderada (ej. 0.999997 en vez de 1.0), que de otro modo
        # sklearn.metrics.log_loss reporta como advertencia.
        return weighted_sum / weighted_sum.sum(axis=1, keepdims=True)

    def explain(self, X: pd.DataFrame) -> dict[str, float]:
        """Combina las importancias de cada modelo base ponderadas igual
        que sus probabilidades — una feature que es importante para varios
        modelos base sube más en el ranking combinado."""
        combined: dict[str, float] = {}
        for model, weight in zip(self._base_models, self._weights):
            for feature, importance in model.explain(X).items():
                combined[feature] = combined.get(feature, 0.0) + importance * weight
        return dict(sorted(combined.items(), key=lambda item: -item[1])[:10])
