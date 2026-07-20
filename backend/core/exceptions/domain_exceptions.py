"""Excepciones de dominio. Todas heredan de DomainException para que la capa
API pueda mapearlas de forma consistente a respuestas HTTP explícitas
(ver api/main.py exception_handler), en vez de dejarlas caer como error 500 genérico.
"""


class DomainException(Exception):
    """Base de toda excepción de reglas de negocio."""


class ModelNotReadyError(DomainException):
    """No existe un modelo campeón activo para el ticker/timeframe solicitado."""


class StaleDataError(DomainException):
    """Los datos de mercado disponibles son demasiado antiguos para generar
    una predicción confiable. Se rechaza la predicción en vez de servir
    un resultado con datos desactualizados disfrazado de tiempo real."""


class InvalidRiskConfigurationError(DomainException):
    """El perfil de riesgo configurado viola alguna regla de consistencia interna."""


class ModelRejectedError(DomainException):
    """Ningún modelo candidato superó los criterios de aceptación
    (overfitting, inestabilidad entre folds). No se promueve un campeón."""


class InsufficientDataError(DomainException):
    """No hay suficientes datos históricos para ejecutar walk-forward validation
    u otra operación que requiere un mínimo de observaciones."""


class BacktestExecutionError(DomainException):
    """Fallo durante la ejecución de un backtest."""
