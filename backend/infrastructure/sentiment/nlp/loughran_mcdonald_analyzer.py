from __future__ import annotations

from core.ports.sentiment_provider import SentimentAnalyzerPort, SentimentScore


class LoughranMcDonaldAnalyzer(SentimentAnalyzerPort):
    """Analiza sentimiento usando el diccionario Loughran-McDonald, el
    estándar académico y de industria para texto financiero FORMAL
    (reportes 10-K/10-Q, comunicados de resultados, actas de directorio).

    Fortaleza: reconoce correctamente vocabulario contable/regulatorio
    (ej. "litigation", "impairment", "bankruptcy", "going concern").
    Debilidad conocida: NO reconoce bien el lenguaje coloquial de
    titulares de prensa (ej. "surges", "beats estimates", "tanks") porque
    el diccionario se construyó a partir de documentos regulatorios, no
    de periodismo financiero. Por eso este analizador se combina con uno
    de propósito más general en `CompositeSentimentAnalyzer`.
    """

    def __init__(self) -> None:
        import pysentiment2 as ps

        self._lm = ps.LM()

    def analyze(self, text: str) -> SentimentScore:
        tokens = self._lm.tokenize(text)
        result = self._lm.get_score(tokens)

        total_hits = result["Positive"] + result["Negative"]
        # Sin ninguna palabra del diccionario LM presente, el resultado es
        # 0 pero NO es una afirmación de neutralidad real — es ausencia de
        # señal. confidence baja comunica exactamente eso.
        confidence = min(total_hits / 5.0, 1.0) if total_hits > 0 else 0.0

        return SentimentScore(
            polarity=float(result["Polarity"]),
            confidence=float(confidence),
            method="loughran_mcdonald",
        )
