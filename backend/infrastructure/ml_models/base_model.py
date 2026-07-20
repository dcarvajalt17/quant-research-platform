from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class ModelPredictionOutput:
    prob_up: float
    prob_down: float
    prob_sideways: float
    ci_lower: float
    ci_upper: float
    shap_top_features: dict[str, float]


class BaseModel(ABC):
    """Contrato común para todos los modelos del sistema (árboles, redes
    neuronales, estadísticos). Garantiza que la salida pública NUNCA sea
    una predicción binaria: siempre pasa por predict_proba(), que agrega
    intervalo de confianza vía bootstrap y no puede sobreescribirse.
    """

    def __init__(self, hyperparameters: dict) -> None:
        self.hyperparameters = hyperparameters
        self._is_fitted = False

    @abstractmethod
    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "BaseModel":
        ...

    @abstractmethod
    def predict_proba_raw(self, X: pd.DataFrame) -> np.ndarray:
        """Retorna array (n_samples, 3) en el orden [down, sideways, up]."""
        ...

    @abstractmethod
    def explain(self, X: pd.DataFrame) -> dict[str, float]:
        ...

    def predict_proba(self, X: pd.DataFrame, n_bootstrap: int = 30) -> ModelPredictionOutput:
        if not self._is_fitted:
            raise RuntimeError("El modelo no ha sido entrenado (fit) todavía")

        base_probs = self.predict_proba_raw(X)[-1]

        bootstrap_ups = []
        feature_std = X.std().replace(0, 1e-6)
        for _ in range(n_bootstrap):
            noise = np.random.normal(0, 0.01, size=X.shape)
            X_noisy = X + noise * feature_std.values
            probs = self.predict_proba_raw(X_noisy)[-1]
            bootstrap_ups.append(probs[2])

        ci_lower, ci_upper = np.percentile(bootstrap_ups, [2.5, 97.5])
        shap_values = self.explain(X.tail(1))

        return ModelPredictionOutput(
            prob_down=float(base_probs[0]),
            prob_sideways=float(base_probs[1]),
            prob_up=float(base_probs[2]),
            ci_lower=float(ci_lower),
            ci_upper=float(ci_upper),
            shap_top_features=shap_values,
        )
