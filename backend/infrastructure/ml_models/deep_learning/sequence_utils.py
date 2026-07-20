from __future__ import annotations

import numpy as np
import pandas as pd
import torch


def make_sequences(X: pd.DataFrame, sequence_length: int, device: torch.device) -> torch.Tensor:
    """Convierte un DataFrame de features (n_rows, n_features) en un tensor
    de secuencias (n_sequences, sequence_length, n_features), donde cada
    secuencia i termina en la fila i (ventana deslizante hacia atrás).

    n_sequences = n_rows - sequence_length + 1. La secuencia en la posición
    -1 del tensor resultante siempre corresponde a la última fila de X,
    lo cual es lo que BaseModel.predict_proba() espera al indexar `[-1]`.
    """
    if len(X) < sequence_length:
        raise ValueError(
            f"Se requieren al menos {sequence_length} filas para construir una "
            f"secuencia, hay {len(X)}"
        )
    values = X.values.astype(np.float32)
    windows = [values[i - sequence_length : i] for i in range(sequence_length, len(values) + 1)]
    return torch.tensor(np.array(windows), device=device)


def align_labels_to_sequences(y: pd.Series, sequence_length: int) -> pd.Series:
    """La etiqueta de la secuencia que termina en la fila i es la etiqueta
    de esa misma fila i (predecir el futuro inmediato a partir de la
    ventana de contexto que termina en el presente)."""
    return y.iloc[sequence_length - 1 :]
