from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True)
class NewsHeadline:
    """Una noticia cruda, tal como llega del recolector, antes de análisis."""

    headline: str
    source: str
    published_at: datetime
    url: str | None = None
    ticker_symbol: str | None = None


@dataclass(frozen=True)
class SentimentScore:
    """Resultado de analizar el sentimiento de un texto.

    `polarity` va de -1 (muy negativo) a +1 (muy positivo). `confidence`
    indica qué tan segura está la técnica de análisis de su propio
    resultado (no confundir con la confianza del modelo de mercado) —
    por ejemplo, un texto sin ninguna palabra reconocida por el
    diccionario financiero tiene confidence baja, aunque el score sea 0.
    """

    polarity: float
    confidence: float
    method: str


class NewsCollectorPort(ABC):
    """Contrato para recolectar noticias de fuentes públicas permitidas.
    Implementaciones concretas: RSS feeds públicos, APIs de noticias con
    licencia, etc. — nunca scraping de contenido con copyright ni fuentes
    no autorizadas."""

    @abstractmethod
    async def fetch_headlines(
        self, ticker_symbol: str, start: datetime, end: datetime
    ) -> list[NewsHeadline]:
        ...


class SentimentAnalyzerPort(ABC):
    """Contrato para analizar el sentimiento de un texto. Distintas
    implementaciones capturan distintos registros de lenguaje (ver
    composite_sentiment_analyzer.py para la justificación de combinar
    varias)."""

    @abstractmethod
    def analyze(self, text: str) -> SentimentScore:
        ...
