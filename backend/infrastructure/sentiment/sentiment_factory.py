from __future__ import annotations

from core.ports.sentiment_provider import SentimentAnalyzerPort
from infrastructure.sentiment.nlp.composite_sentiment_analyzer import CompositeSentimentAnalyzer
from infrastructure.sentiment.nlp.loughran_mcdonald_analyzer import LoughranMcDonaldAnalyzer
from infrastructure.sentiment.nlp.vader_analyzer import VaderAnalyzer


def build_default_sentiment_analyzer() -> SentimentAnalyzerPort:
    """Configuración recomendada por defecto: combina Loughran-McDonald
    (lenguaje financiero formal) con VADER (titulares informales), para
    cubrir ambos registros de lenguaje sin tener que elegir uno solo.

    Ver docstrings de cada analizador para el detalle de qué reconoce
    bien y qué se le escapa a cada uno individualmente.
    """
    return CompositeSentimentAnalyzer([LoughranMcDonaldAnalyzer(), VaderAnalyzer()])
