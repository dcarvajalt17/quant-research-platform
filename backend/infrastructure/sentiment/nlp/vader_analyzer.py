from __future__ import annotations

from core.ports.sentiment_provider import SentimentAnalyzerPort, SentimentScore


class VaderAnalyzer(SentimentAnalyzerPort):
    """Analiza sentimiento con VADER, un lexicón de propósito general
    calibrado originalmente para redes sociales.

    Fortaleza: captura bien el tono de titulares periodísticos informales
    ("stock soars", "shares plunge", "investors cheer"). Debilidad
    conocida: no distingue matices financieros formales (ej. no reconoce
    "impairment" o "going concern" como términos negativos específicos
    del dominio) y puede sobre-reaccionar a adjetivos genéricos que en
    contexto financiero no necesariamente implican una lectura de mercado
    correcta. Se combina con Loughran-McDonald en `CompositeSentimentAnalyzer`
    precisamente para cubrir esta brecha.
    """

    def __init__(self) -> None:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

        self._analyzer = SentimentIntensityAnalyzer()

    def analyze(self, text: str) -> SentimentScore:
        scores = self._analyzer.polarity_scores(text)
        # VADER siempre produce un score de neutralidad (`neu`); se usa
        # el complemento como proxy de confianza (más lejos de neutral
        # implica más señal detectada, en cualquier dirección).
        confidence = 1.0 - scores["neu"]

        return SentimentScore(
            polarity=float(scores["compound"]),
            confidence=float(confidence),
            method="vader",
        )
