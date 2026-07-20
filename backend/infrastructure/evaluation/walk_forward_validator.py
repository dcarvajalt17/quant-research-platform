from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from core.exceptions.domain_exceptions import InsufficientDataError


@dataclass
class WalkForwardSplit:
    fold_index: int
    X_train: pd.DataFrame
    y_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series
    train_period: tuple
    val_period: tuple


class WalkForwardValidator:
    """Genera splits de entrenamiento/validación que respetan estrictamente
    el orden temporal: nunca se entrena con datos posteriores a los de
    validación. Es el criterio de aceptación final de un modelo (Fase 6),
    a diferencia de TimeSeriesCV que se usa solo para tuning rápido.
    """

    def __init__(
        self,
        n_splits: int = 5,
        val_size: int = 60,
        min_train_size: int = 500,
        mode: str = "expanding",
        gap: int = 1,
    ) -> None:
        if mode not in ("expanding", "rolling"):
            raise ValueError("mode debe ser 'expanding' o 'rolling'")
        self.n_splits = n_splits
        self.val_size = val_size
        self.min_train_size = min_train_size
        self.mode = mode
        self.gap = gap

    def split(self, X: pd.DataFrame, y: pd.Series) -> list[WalkForwardSplit]:
        n = len(X)
        total_val_needed = self.n_splits * self.val_size
        if n < self.min_train_size + total_val_needed:
            raise InsufficientDataError(
                f"Datos insuficientes: se requieren al menos "
                f"{self.min_train_size + total_val_needed} barras, hay {n}"
            )

        splits: list[WalkForwardSplit] = []
        for fold in range(self.n_splits):
            val_start = self.min_train_size + fold * self.val_size
            val_end = val_start + self.val_size
            train_start = 0 if self.mode == "expanding" else max(0, val_start - self.min_train_size)
            train_end = val_start - self.gap

            X_train, y_train = X.iloc[train_start:train_end], y.iloc[train_start:train_end]
            X_val, y_val = X.iloc[val_start:val_end], y.iloc[val_start:val_end]

            splits.append(
                WalkForwardSplit(
                    fold_index=fold,
                    X_train=X_train,
                    y_train=y_train,
                    X_val=X_val,
                    y_val=y_val,
                    train_period=(X_train.index[0], X_train.index[-1]),
                    val_period=(X_val.index[0], X_val.index[-1]),
                )
            )
        return splits
