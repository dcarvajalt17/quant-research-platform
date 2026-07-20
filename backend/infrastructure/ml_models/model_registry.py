"""Registro central de modelos disponibles en el sistema (árboles + deep learning).

Usado por TrainMultiModelUseCase (Fase 6) para resolver dinámicamente la
clase de modelo a partir de un nombre string (ej. "xgboost", "lstm"), sin
acoplar el caso de uso a imports directos de cada librería de ML.
"""
from __future__ import annotations

from infrastructure.ml_models.base_model import BaseModel
from infrastructure.ml_models.deep_learning.gru_model import GRUModel
from infrastructure.ml_models.deep_learning.lstm_model import LSTMModel
from infrastructure.ml_models.deep_learning.transformer_model import TransformerModel
from infrastructure.ml_models.tree_based.catboost_model import CatBoostModel
from infrastructure.ml_models.tree_based.lightgbm_model import LightGBMModel
from infrastructure.ml_models.tree_based.random_forest_model import RandomForestModel
from infrastructure.ml_models.tree_based.xgboost_model import XGBoostModel

TREE_BASED_MODEL_REGISTRY: dict[str, type[BaseModel]] = {
    "xgboost": XGBoostModel,
    "lightgbm": LightGBMModel,
    "catboost": CatBoostModel,
    "random_forest": RandomForestModel,
}

DEEP_LEARNING_MODEL_REGISTRY: dict[str, type[BaseModel]] = {
    "lstm": LSTMModel,
    "gru": GRUModel,
    "transformer": TransformerModel,
}

MODEL_REGISTRY: dict[str, type[BaseModel]] = {
    **TREE_BASED_MODEL_REGISTRY,
    **DEEP_LEARNING_MODEL_REGISTRY,
}


def resolve_model(model_name: str) -> type[BaseModel]:
    """Resuelve un nombre de modelo (de cualquier familia) a su clase.
    Lanza KeyError explícito con el listado de opciones válidas si el
    nombre no existe."""
    try:
        return MODEL_REGISTRY[model_name]
    except KeyError as exc:
        valid = ", ".join(sorted(MODEL_REGISTRY))
        raise KeyError(f"Modelo '{model_name}' desconocido. Opciones válidas: {valid}") from exc


def resolve_tree_based_model(model_name: str) -> type[BaseModel]:
    """Alias retrocompatible restringido a modelos de árboles."""
    try:
        return TREE_BASED_MODEL_REGISTRY[model_name]
    except KeyError as exc:
        valid = ", ".join(sorted(TREE_BASED_MODEL_REGISTRY))
        raise KeyError(f"Modelo '{model_name}' desconocido. Opciones válidas: {valid}") from exc
