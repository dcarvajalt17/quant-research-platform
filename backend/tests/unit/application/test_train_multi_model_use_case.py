import numpy as np
import pandas as pd
import pytest

from application.use_cases.train_multi_model import TrainMultiModelInput, TrainMultiModelUseCase
from core.exceptions.domain_exceptions import ModelRejectedError
from infrastructure.evaluation.overfitting_detector import OverfittingDetector
from infrastructure.evaluation.walk_forward_validator import WalkForwardValidator


def _make_dataset_with_real_signal(n_rows: int = 700, seed: int = 3):
    """Dataset donde SÍ hay una relación real y aprendible entre features
    y etiqueta, para que el walk-forward pueda mostrar un modelo aceptado."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-01", periods=n_rows, freq="h")
    X = pd.DataFrame(
        rng.normal(size=(n_rows, 5)), columns=[f"f{i}" for i in range(5)], index=dates
    )
    score = X["f0"] * 2.0 - X["f1"] * 1.5 + rng.normal(0, 0.3, n_rows)
    y = pd.Series(1, index=X.index)
    y[score > 0.8] = 2
    y[score < -0.8] = 0
    return X, y


# Hiperparámetros deliberadamente conservadores: con solo ~400 filas de
# entrenamiento por fold, un XGBoost/LightGBM con la configuración por
# defecto (300 árboles) memoriza el ruido y el walk-forward lo rechaza
# correctamente por sobreajuste. Esto simula lo que Optuna encontraría
# tras optimizar (ver Fase 5) en vez de forzar el resultado.
CONSERVATIVE_HYPERPARAMS = {
    "xgboost": {"n_estimators": 40, "max_depth": 3, "reg_lambda": 5.0},
    "lightgbm": {"n_estimators": 40, "num_leaves": 7, "reg_lambda": 5.0, "min_child_samples": 30},
    "random_forest": {"n_estimators": 100, "max_depth": 4, "min_samples_leaf": 20},
}


def _make_pure_noise_dataset(n_rows: int = 700, seed: int = 9):
    """Dataset SIN relación real entre features y etiqueta — cualquier
    modelo entrenado aquí debería mostrar inestabilidad entre folds o no
    superar el baseline, sirviendo como caso de control."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-01", periods=n_rows, freq="h")
    X = pd.DataFrame(
        rng.normal(size=(n_rows, 5)), columns=[f"f{i}" for i in range(5)], index=dates
    )
    y = pd.Series(rng.integers(0, 3, n_rows), index=dates)
    return X, y


class TestTrainMultiModelUseCase:
    def test_selects_champion_among_accepted_candidates(self):
        X, y = _make_dataset_with_real_signal()
        use_case = TrainMultiModelUseCase(
            walk_forward_validator=WalkForwardValidator(n_splits=3, val_size=50, min_train_size=400),
        )

        result = use_case.execute(
            TrainMultiModelInput(
                X=X, y=y, model_names=["xgboost", "random_forest"],
                hyperparameters_by_model=CONSERVATIVE_HYPERPARAMS,
            )
        )

        assert result.champion_name in ("xgboost", "random_forest")
        assert result.champion_model is not None
        assert len(result.all_candidates) == 2
        assert any(c["accepted"] for c in result.all_candidates)

    def test_champion_has_lowest_val_log_loss_among_accepted(self):
        X, y = _make_dataset_with_real_signal()
        use_case = TrainMultiModelUseCase(
            walk_forward_validator=WalkForwardValidator(n_splits=3, val_size=50, min_train_size=400),
        )

        result = use_case.execute(
            TrainMultiModelInput(
                X=X, y=y, model_names=["xgboost", "random_forest", "lightgbm"],
                hyperparameters_by_model=CONSERVATIVE_HYPERPARAMS,
            )
        )

        accepted_scores = [c["val_log_loss"] for c in result.all_candidates if c["accepted"]]
        assert result.champion_val_log_loss == min(accepted_scores)

    def test_raises_when_no_model_meets_acceptance_criteria(self):
        """Con un detector de overfitting extremadamente estricto (umbral
        de gap casi cero), ningún modelo real debería poder pasar —
        verifica que el sistema prefiere no predecir a predecir sin validar."""
        X, y = _make_dataset_with_real_signal()
        strict_detector = OverfittingDetector(max_gap_ratio=0.0001, max_fold_std=0.0001)
        use_case = TrainMultiModelUseCase(
            walk_forward_validator=WalkForwardValidator(n_splits=3, val_size=50, min_train_size=400),
            overfitting_detector=strict_detector,
        )

        with pytest.raises(ModelRejectedError, match="No se promueve campeón"):
            use_case.execute(TrainMultiModelInput(X=X, y=y, model_names=["xgboost"]))

    def test_voting_ensemble_included_when_requested(self):
        X, y = _make_dataset_with_real_signal()
        use_case = TrainMultiModelUseCase(
            walk_forward_validator=WalkForwardValidator(n_splits=3, val_size=50, min_train_size=400),
        )

        result = use_case.execute(
            TrainMultiModelInput(
                X=X, y=y, model_names=["xgboost", "random_forest"],
                hyperparameters_by_model=CONSERVATIVE_HYPERPARAMS,
                include_ensemble=True, ensemble_method="voting",
            )
        )

        candidate_names = [c["model_name"] for c in result.all_candidates]
        assert "ensemble_voting" in candidate_names

    def test_stacking_ensemble_included_when_requested(self):
        X, y = _make_dataset_with_real_signal()
        use_case = TrainMultiModelUseCase(
            walk_forward_validator=WalkForwardValidator(n_splits=3, val_size=50, min_train_size=400),
        )

        result = use_case.execute(
            TrainMultiModelInput(
                X=X, y=y, model_names=["xgboost", "random_forest"],
                hyperparameters_by_model=CONSERVATIVE_HYPERPARAMS,
                include_ensemble=True, ensemble_method="stacking",
            )
        )

        candidate_names = [c["model_name"] for c in result.all_candidates]
        assert "ensemble_stacking" in candidate_names

    def test_insufficient_data_raises_before_training_anything(self):
        X, y = _make_dataset_with_real_signal(n_rows=50)
        use_case = TrainMultiModelUseCase()
        with pytest.raises(Exception):
            use_case.execute(TrainMultiModelInput(X=X, y=y, model_names=["xgboost"]))
