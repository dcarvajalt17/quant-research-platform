from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd


class FeatureTransformer(ABC):
    """Contrato común para toda transformación de feature engineering.
    Cada transformer declara qué columnas produce, para trazabilidad
    en feature_sets.feature_list (ver esquema de base de datos)."""

    @abstractmethod
    def fit(self, df: pd.DataFrame) -> "FeatureTransformer":
        ...

    @abstractmethod
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        ...

    @abstractmethod
    def output_columns(self) -> list[str]:
        ...

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)
