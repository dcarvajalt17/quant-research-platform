from __future__ import annotations

from core.ports.sentiment_provider import SentimentAnalyzerPort, SentimentScore


class CompositeSentimentAnalyzer(SentimentAnalyzerPort):
    """Combina varios analizadores ponderando cada resultado por su propia
    confianza — así, para un titular informal ("stock soars"), donde LM no
    reconoce nada (confidence=0) y VADER sí, el resultado final se apoya
    casi enteramente en VADER; para un texto formal ("goodwill impairment
    charge"), donde LM reconoce vocabulario específico y VADER no detecta
    nada relevante, ocurre lo inverso.

    Si NINGÚN analizador tiene confianza (texto sin señal reconocible por
    ninguno de los dos vocabularios), el resultado es polaridad 0 con
    confianza 0 — se comunica honestamente la ausencia de señal, en vez
    de inventar un score.
    """

    def __init__(self, analyzers: list[SentimentAnalyzerPort]) -> None:
        if not analyzers:
            raise ValueError("CompositeSentimentAnalyzer requiere al menos un analizador")
        self._analyzers = analyzers

    def analyze(self, text: str) -> SentimentScore:
        results = [a.analyze(text) for a in self._analyzers]
        total_confidence = sum(r.confidence for r in results)

        if total_confidence == 0:
            return SentimentScore(polarity=0.0, confidence=0.0, method="composite(no_signal)")

        weighted_polarity = sum(r.polarity * r.confidence for r in results) / total_confidence
        avg_confidence = total_confidence / len(results)
        methods = "+".join(r.method for r in results)

        return SentimentScore(
            polarity=float(weighted_polarity),
            confidence=float(avg_confidence),
            method=f"composite({methods})",
        )
