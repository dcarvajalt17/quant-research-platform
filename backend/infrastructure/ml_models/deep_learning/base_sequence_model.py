from __future__ import annotations

from abc import abstractmethod

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from infrastructure.ml_models.base_model import BaseModel, ModelPredictionOutput
from infrastructure.ml_models.deep_learning.sequence_utils import align_labels_to_sequences, make_sequences


class BaseSequenceModel(BaseModel):
    """Clase base para modelos secuenciales (LSTM, GRU, Transformer).

    Factoriza lo que es idéntico entre ellos: construcción de secuencias,
    bucle de entrenamiento (Adam + CrossEntropy + mini-batches), e
    inferencia. Cada subclase solo aporta `_build_network()`, que define
    la arquitectura específica.

    Explicabilidad: en vez de shap.GradientExplainer (mencionado en el
    diseño original, Fase 5) se usa aquí Gradient × Input — una técnica de
    atribución basada en gradientes igualmente reconocida, más estable y
    barata de calcular para series temporales cortas, evitando la
    inestabilidad numérica que GradientExplainer puede mostrar con
    arquitecturas recurrentes sobre pocos datos de background.
    """

    def __init__(self, hyperparameters: dict, sequence_length: int = 30) -> None:
        super().__init__(hyperparameters)
        self.sequence_length = sequence_length
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._network: nn.Module | None = None
        self._feature_columns: list[str] = []

    @abstractmethod
    def _build_network(self, input_size: int) -> nn.Module:
        ...

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "BaseSequenceModel":
        self._feature_columns = X_train.columns.tolist()
        self._network = self._build_network(input_size=len(self._feature_columns)).to(self._device)

        optimizer = torch.optim.Adam(
            self._network.parameters(), lr=self.hyperparameters.get("lr", 1e-3)
        )
        criterion = nn.CrossEntropyLoss()

        X_seq = make_sequences(X_train[self._feature_columns], self.sequence_length, self._device)
        y_aligned = align_labels_to_sequences(y_train, self.sequence_length)
        y_seq = torch.tensor(y_aligned.values, dtype=torch.long, device=self._device)

        epochs = self.hyperparameters.get("epochs", 30)
        batch_size = self.hyperparameters.get("batch_size", 32)

        self._network.train()
        for _ in range(epochs):
            permutation = torch.randperm(X_seq.size(0))
            for i in range(0, X_seq.size(0), batch_size):
                idx = permutation[i : i + batch_size]
                batch_X, batch_y = X_seq[idx], y_seq[idx]

                optimizer.zero_grad()
                probs = self._network(batch_X)
                loss = criterion(torch.log(probs.clamp_min(1e-9)), batch_y)
                loss.backward()
                optimizer.step()

        self._is_fitted = True
        return self

    def predict_proba_raw(self, X: pd.DataFrame) -> np.ndarray:
        if self._network is None:
            raise RuntimeError("El modelo no ha sido entrenado (fit) todavía")
        self._network.eval()
        X_seq = make_sequences(X[self._feature_columns], self.sequence_length, self._device)
        with torch.no_grad():
            probs = self._network(X_seq)
        return probs.cpu().numpy()

    def explain(self, X: pd.DataFrame) -> dict[str, float]:
        """Atribución Gradient × Input sobre la última secuencia disponible:
        para cada feature, mide cuánto contribuye su valor (ponderado por
        la sensibilidad del modelo a ese valor) a la probabilidad de la
        clase predicha, promediado sobre los pasos temporales de la ventana.
        """
        if self._network is None:
            raise RuntimeError("El modelo no ha sido entrenado (fit) todavía")

        self._network.eval()
        X_context = X[self._feature_columns].tail(max(self.sequence_length, len(X)))
        if len(X_context) < self.sequence_length:
            raise ValueError(
                f"Se requieren al menos {self.sequence_length} filas de contexto para explicar"
            )

        X_seq = make_sequences(X_context, self.sequence_length, self._device)
        last_sequence = X_seq[-1:].clone().requires_grad_(True)

        probs = self._network(last_sequence)
        predicted_class = probs.argmax(dim=1)
        target_prob = probs[0, predicted_class]

        self._network.zero_grad()
        target_prob.backward()

        gradients = last_sequence.grad[0]  # (sequence_length, n_features)
        attribution = (gradients * last_sequence.detach()[0]).abs().mean(dim=0)  # (n_features,)

        importance = pd.Series(attribution.cpu().numpy(), index=self._feature_columns)
        return importance.nlargest(10).to_dict()

    def predict_proba(self, X: pd.DataFrame, n_bootstrap: int = 30) -> ModelPredictionOutput:
        """Override de BaseModel.predict_proba(): a diferencia de los modelos
        tabulares, aquí `explain()` necesita `sequence_length` filas de
        contexto (no solo la última fila) para reconstruir la ventana
        temporal que el modelo realmente usa al predecir. El resto de la
        lógica (bootstrap para intervalo de confianza) es idéntica a la
        clase base.
        """
        if not self._is_fitted:
            raise RuntimeError("El modelo no ha sido entrenado (fit) todavía")

        base_probs = self.predict_proba_raw(X)[-1]

        bootstrap_ups = []
        feature_std = X[self._feature_columns].std().replace(0, 1e-6)
        for _ in range(n_bootstrap):
            noise = np.random.normal(0, 0.01, size=X[self._feature_columns].shape)
            X_noisy = X[self._feature_columns] + noise * feature_std.values
            probs = self.predict_proba_raw(X_noisy)[-1]
            bootstrap_ups.append(probs[2])

        ci_lower, ci_upper = np.percentile(bootstrap_ups, [2.5, 97.5])
        shap_values = self.explain(X)

        return ModelPredictionOutput(
            prob_down=float(base_probs[0]),
            prob_sideways=float(base_probs[1]),
            prob_up=float(base_probs[2]),
            ci_lower=float(ci_lower),
            ci_upper=float(ci_upper),
            shap_top_features=shap_values,
        )
