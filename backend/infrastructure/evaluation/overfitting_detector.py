from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class OverfittingReport:
    train_score: float
    val_score: float
    gap_ratio: float
    is_overfitting: bool
    fold_variance: float
    is_unstable_across_folds: bool


class OverfittingDetector:
    """Combina dos señales de riesgo de sobreajuste:
    1. Gap entre score de entrenamiento y validación.
    2. Varianza del score de validación entre folds de walk-forward
       (inestabilidad: el modelo funciona en un régimen de mercado y falla en otro).
    """

    def __init__(self, max_gap_ratio: float = 0.25, max_fold_std: float = 0.15) -> None:
        self.max_gap_ratio = max_gap_ratio
        self.max_fold_std = max_fold_std

    def evaluate(self, train_scores: list[float], val_scores: list[float]) -> OverfittingReport:
        if not train_scores or not val_scores:
            raise ValueError("train_scores y val_scores no pueden estar vacíos")

        avg_train = float(np.mean(train_scores))
        avg_val = float(np.mean(val_scores))
        gap_ratio = abs(avg_train - avg_val) / (abs(avg_train) + 1e-9)
        fold_std = float(np.std(val_scores))

        return OverfittingReport(
            train_score=avg_train,
            val_score=avg_val,
            gap_ratio=gap_ratio,
            is_overfitting=gap_ratio > self.max_gap_ratio,
            fold_variance=fold_std,
            is_unstable_across_folds=fold_std > self.max_fold_std,
        )
