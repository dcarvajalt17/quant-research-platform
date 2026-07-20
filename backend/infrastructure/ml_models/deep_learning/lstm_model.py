from __future__ import annotations

import torch
import torch.nn as nn

from infrastructure.ml_models.deep_learning.base_sequence_model import BaseSequenceModel

DEFAULT_HYPERPARAMETERS = {
    "hidden_size": 64,
    "num_layers": 2,
    "dropout": 0.2,
    "lr": 1e-3,
    "epochs": 30,
    "batch_size": 32,
}


class _LSTMNetwork(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, num_layers: int, dropout: float) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size,
            hidden_size,
            num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(hidden_size, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        last_step = out[:, -1, :]
        return torch.softmax(self.fc(last_step), dim=1)


class LSTMModel(BaseSequenceModel):
    """Red LSTM para clasificación multiclase de escenarios de mercado
    (down=0, sideways=1, up=2) sobre ventanas deslizantes de `sequence_length`
    barras. Captura dependencias temporales de largo plazo mejor que los
    modelos de árboles, a costa de requerir más datos y mayor riesgo de
    sobreajuste — por eso su aceptación depende estrictamente del walk-forward
    validation (Fase 6), igual que el resto de modelos.
    """

    def __init__(self, hyperparameters: dict | None = None, sequence_length: int = 30) -> None:
        params = {**DEFAULT_HYPERPARAMETERS, **(hyperparameters or {})}
        super().__init__(params, sequence_length=sequence_length)

    def _build_network(self, input_size: int) -> nn.Module:
        return _LSTMNetwork(
            input_size=input_size,
            hidden_size=self.hyperparameters["hidden_size"],
            num_layers=self.hyperparameters["num_layers"],
            dropout=self.hyperparameters["dropout"],
        )
