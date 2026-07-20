from __future__ import annotations

import math

import torch
import torch.nn as nn

from infrastructure.ml_models.deep_learning.base_sequence_model import BaseSequenceModel

DEFAULT_HYPERPARAMETERS = {
    "d_model": 64,
    "num_heads": 4,
    "num_encoder_layers": 2,
    "dim_feedforward": 128,
    "dropout": 0.1,
    "lr": 1e-3,
    "epochs": 30,
    "batch_size": 32,
}


class _PositionalEncoding(nn.Module):
    """Codificación posicional sinusoidal estándar (Vaswani et al., 2017).

    Necesaria porque un Transformer, a diferencia de LSTM/GRU, no procesa
    la secuencia de forma recurrente — no tiene noción intrínseca de orden
    temporal salvo la que se le inyecta explícitamente aquí.
    """

    def __init__(self, d_model: int, max_len: int = 500) -> None:
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1), :]


class _TransformerNetwork(nn.Module):
    def __init__(
        self,
        input_size: int,
        d_model: int,
        num_heads: int,
        num_encoder_layers: int,
        dim_feedforward: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.input_projection = nn.Linear(input_size, d_model)
        self.positional_encoding = _PositionalEncoding(d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)
        self.fc = nn.Linear(d_model, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_projection(x)
        x = self.positional_encoding(x)
        encoded = self.encoder(x)
        # Se usa el último paso temporal (representa el "presente") como
        # resumen de la secuencia para clasificar, análogo a usar el último
        # hidden state en LSTM/GRU.
        last_step = encoded[:, -1, :]
        return torch.softmax(self.fc(last_step), dim=1)


class TransformerModel(BaseSequenceModel):
    """Transformer encoder-only para clasificación de escenarios de mercado.

    Frente a LSTM/GRU, el mecanismo de self-attention le permite ponderar
    directamente la relación entre cualquier par de barras de la ventana
    (no solo secuencialmente), lo que puede capturar mejor patrones no
    contiguos (ej. relación entre una vela de hace 20 periodos y la
    situación actual) — a costa de requerir más datos para entrenar bien
    y ser más sensible a overfitting en ventanas cortas, de nuevo
    controlado por el criterio de aceptación de walk-forward (Fase 6).
    """

    def __init__(self, hyperparameters: dict | None = None, sequence_length: int = 30) -> None:
        params = {**DEFAULT_HYPERPARAMETERS, **(hyperparameters or {})}
        super().__init__(params, sequence_length=sequence_length)

    def _build_network(self, input_size: int) -> nn.Module:
        return _TransformerNetwork(
            input_size=input_size,
            d_model=self.hyperparameters["d_model"],
            num_heads=self.hyperparameters["num_heads"],
            num_encoder_layers=self.hyperparameters["num_encoder_layers"],
            dim_feedforward=self.hyperparameters["dim_feedforward"],
            dropout=self.hyperparameters["dropout"],
        )
