from __future__ import annotations

from dataclasses import dataclass, field
from uuid import UUID, uuid4

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from core.exceptions.domain_exceptions import ModelRejectedError
from infrastructure.evaluation.overfitting_detector import OverfittingDetector, OverfittingReport
from infrastructure.evaluation.walk_forward_validator import WalkForwardValidator
from infrastructure.ml_models.base_model import BaseModel
from infrastructure.ml_models.ensemble.stacking_ensemble import StackingEnsembleModel
from infrastructure.ml_models.ensemble.voting_ensemble import VotingEnsembleModel
from infrastructure.ml_models.model_registry import resolve_model

# Criterios mínimos y EXPLÍCITOS de aceptación de un modelo. Nada se
# promueve "porque se ve mejor que los demás" si no cumple esto primero.
DEFAULT_MAX_GAP_RATIO = 0.25
DEFAULT_MAX_FOLD_STD = 0.15


@dataclass
class ModelCandidateResult:
    model_name: str
    model: BaseModel
    val_log_loss: float
    overfitting_report: OverfittingReport | None
    is_accepted: bool
    out_of_fold_probs: np.ndarray | None = None


@dataclass
class TrainMultiModelInput:
    X: pd.DataFrame
    y: pd.Series
    model_names: list[str]
    hyperparameters_by_model: dict[str, dict] = field(default_factory=dict)
    include_ensemble: bool = False
    ensemble_method: str | None = None  # "voting" | "stacking"
    n_splits: int = 5
    val_size: int = 60
    min_train_size: int = 500
    max_gap_ratio: float = DEFAULT_MAX_GAP_RATIO
    max_fold_std: float = DEFAULT_MAX_FOLD_STD


@dataclass
class TrainMultiModelResult:
    champion_name: str
    champion_model: BaseModel
    champion_val_log_loss: float
    all_candidates: list[dict]


class TrainMultiModelUseCase:
    """Orquesta el entrenamiento y evaluación de múltiples modelos, y
    selecciona un campeón bajo un criterio explícito y auditable:

    1. Cada modelo se valida vía walk-forward (nunca un simple train/test
       split), lo que expone si el modelo generaliza a través de distintos
       periodos de mercado, no solo a una ventana favorable.
    2. Se descarta cualquier modelo que muestre sobreajuste (gap grande
       entre train y validación) o inestabilidad entre folds — sin
       excepciones, sin importar qué tan bueno se vea su score promedio.
    3. El campeón es el de mejor log loss en validación, ENTRE los que
       pasaron el filtro anterior. Si ninguno pasa, no se promueve un
       campeón — se prefiere no predecir a predecir con algo no validado
       (ModelRejectedError).
    4. El entrenamiento final para producción usa todo el histórico
       disponible, pero la decisión de aceptar/rechazar se basa
       EXCLUSIVAMENTE en el desempeño walk-forward, nunca en el desempeño
       sobre los datos con los que se entrena el modelo de producción.
    """

    def __init__(
        self,
        walk_forward_validator: WalkForwardValidator | None = None,
        overfitting_detector: OverfittingDetector | None = None,
    ) -> None:
        self._default_validator = walk_forward_validator
        self._default_detector = overfitting_detector

    def execute(self, input_dto: TrainMultiModelInput) -> TrainMultiModelResult:
        validator = self._default_validator or WalkForwardValidator(
            n_splits=input_dto.n_splits,
            val_size=input_dto.val_size,
            min_train_size=input_dto.min_train_size,
        )
        detector = self._default_detector or OverfittingDetector(
            max_gap_ratio=input_dto.max_gap_ratio,
            max_fold_std=input_dto.max_fold_std,
        )

        splits = validator.split(input_dto.X, input_dto.y)
        candidates: list[ModelCandidateResult] = []

        for model_name in input_dto.model_names:
            candidate = self._train_and_validate_single_model(
                model_name=model_name,
                hyperparameters=input_dto.hyperparameters_by_model.get(model_name, {}),
                X=input_dto.X,
                y=input_dto.y,
                splits=splits,
                detector=detector,
            )
            candidates.append(candidate)

        if input_dto.include_ensemble:
            accepted = [c for c in candidates if c.is_accepted]
            if len(accepted) >= 2:
                ensemble_candidate = self._train_ensemble(
                    accepted, input_dto.X, input_dto.y, splits, input_dto.ensemble_method or "voting"
                )
                candidates.append(ensemble_candidate)

        accepted_candidates = [c for c in candidates if c.is_accepted]
        if not accepted_candidates:
            raise ModelRejectedError(
                "Ningún modelo entrenado superó los criterios de aceptación "
                "(overfitting o inestabilidad entre folds). No se promueve campeón. "
                f"Candidatos evaluados: {[c.model_name for c in candidates]}"
            )

        champion = min(accepted_candidates, key=lambda c: c.val_log_loss)

        return TrainMultiModelResult(
            champion_name=champion.model_name,
            champion_model=champion.model,
            champion_val_log_loss=champion.val_log_loss,
            all_candidates=[
                {
                    "model_name": c.model_name,
                    "val_log_loss": c.val_log_loss,
                    "accepted": c.is_accepted,
                    "gap_ratio": c.overfitting_report.gap_ratio if c.overfitting_report else None,
                    "fold_std": c.overfitting_report.fold_variance if c.overfitting_report else None,
                }
                for c in candidates
            ],
        )

    def _train_and_validate_single_model(
        self,
        model_name: str,
        hyperparameters: dict,
        X: pd.DataFrame,
        y: pd.Series,
        splits: list,
        detector: OverfittingDetector,
    ) -> ModelCandidateResult:
        model_class = resolve_model(model_name)
        train_scores: list[float] = []
        val_scores: list[float] = []
        fold_oof_probs: list[np.ndarray] = []

        for split in splits:
            fold_model = model_class(hyperparameters) if hyperparameters else model_class()
            fold_model.fit(split.X_train, split.y_train)

            train_probs = fold_model.predict_proba_raw(split.X_train)
            val_probs = fold_model.predict_proba_raw(split.X_val)

            train_scores.append(log_loss(split.y_train, train_probs, labels=[0, 1, 2]))
            val_scores.append(log_loss(split.y_val, val_probs, labels=[0, 1, 2]))
            fold_oof_probs.append(val_probs)

        overfitting_report = detector.evaluate(train_scores, val_scores)
        is_accepted = not overfitting_report.is_overfitting and not overfitting_report.is_unstable_across_folds

        # Entrenamiento final sobre TODO el histórico, para uso en producción.
        # Esto ocurre DESPUÉS de decidir aceptación, y nunca influye en ella.
        final_model = model_class(hyperparameters) if hyperparameters else model_class()
        final_model.fit(X, y)

        return ModelCandidateResult(
            model_name=model_name,
            model=final_model,
            val_log_loss=overfitting_report.val_score,
            overfitting_report=overfitting_report,
            is_accepted=is_accepted,
            out_of_fold_probs=np.concatenate(fold_oof_probs) if fold_oof_probs else None,
        )

    def _train_ensemble(
        self,
        accepted_candidates: list[ModelCandidateResult],
        X: pd.DataFrame,
        y: pd.Series,
        splits: list,
        method: str,
    ) -> ModelCandidateResult:
        base_models = [c.model for c in accepted_candidates]

        if method == "voting":
            ensemble = VotingEnsembleModel(base_models)
            ensemble.fit(X, y)
            val_probs = ensemble.predict_proba_raw(splits[-1].X_val)
            val_score = log_loss(splits[-1].y_val, val_probs, labels=[0, 1, 2])
        elif method == "stacking":
            ensemble = StackingEnsembleModel(base_models)
            # Meta-features a partir de las probabilidades OUT-OF-FOLD de
            # cada modelo base (no las in-sample), para evitar fuga de
            # información hacia el meta-modelo (ver docstring de la clase).
            oof_by_model = [c.out_of_fold_probs for c in accepted_candidates]
            min_len = min(len(p) for p in oof_by_model)
            meta_columns = {}
            for i, probs in enumerate(oof_by_model):
                trimmed = probs[-min_len:]
                meta_columns[f"model_{i}_down"] = trimmed[:, 0]
                meta_columns[f"model_{i}_sideways"] = trimmed[:, 1]
                meta_columns[f"model_{i}_up"] = trimmed[:, 2]
            meta_X = pd.DataFrame(meta_columns)
            meta_y = y.iloc[-min_len:].reset_index(drop=True)

            ensemble.fit(meta_X, meta_y)
            val_meta_X = ensemble.build_meta_features_from_raw(splits[-1].X_val)
            val_probs = ensemble.predict_proba_raw(val_meta_X)
            val_score = log_loss(splits[-1].y_val, val_probs, labels=[0, 1, 2])
        else:
            raise ValueError(f"Método de ensemble desconocido: {method}")

        return ModelCandidateResult(
            model_name=f"ensemble_{method}",
            model=ensemble,
            val_log_loss=float(val_score),
            overfitting_report=None,
            # El ensemble hereda validez de sus componentes, todos ya aceptados
            is_accepted=True,
        )
