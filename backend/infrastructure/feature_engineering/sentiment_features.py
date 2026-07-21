from __future__ import annotations

from datetime import timedelta

import pandas as pd

from core.ports.sentiment_provider import NewsHeadline, SentimentAnalyzerPort


class SentimentFeatureBuilder:
    """Convierte titulares crudos en features numéricas alineadas al mismo
    índice temporal que usa `TechnicalIndicatorsTransformer`, para poder
    unirlas (`.join()`) al DataFrame de features técnicas antes de
    entrenar cualquier modelo.

    Produce, por cada barra del índice de precios:
    - `sentiment_score_mean`: polaridad promedio ponderada por confianza
      de las noticias en la ventana de lookback (0 si no hubo noticias).
    - `sentiment_score_momentum`: cambio del score respecto a la barra
      anterior — captura si el tono está mejorando o empeorando, no solo
      su nivel absoluto.
    - `news_volume`: cantidad de titulares en la ventana — un pico de
      volumen de noticias es en sí mismo información (evento relevante),
      independientemente de si el tono es positivo o negativo.
    """

    def __init__(
        self,
        analyzer: SentimentAnalyzerPort,
        lookback_hours: int = 24,
        min_confidence_to_count: float = 0.05,
    ) -> None:
        self._analyzer = analyzer
        self._lookback_hours = lookback_hours
        self._min_confidence_to_count = min_confidence_to_count

    def build_features(self, price_index: pd.DatetimeIndex, headlines: list[NewsHeadline]) -> pd.DataFrame:
        scored = [(h.published_at, self._analyzer.analyze(h.headline)) for h in headlines]
        scored = [(ts, score) for ts, score in scored if score.confidence >= self._min_confidence_to_count]

        mean_scores = []
        news_volumes = []

        for ts in price_index:
            window_start = ts - timedelta(hours=self._lookback_hours)
            window_scores = [s for pub_ts, s in scored if window_start <= pub_ts <= ts]

            if not window_scores:
                mean_scores.append(0.0)
                news_volumes.append(0)
                continue

            total_confidence = sum(s.confidence for s in window_scores)
            weighted_mean = sum(s.polarity * s.confidence for s in window_scores) / total_confidence
            mean_scores.append(weighted_mean)
            news_volumes.append(len(window_scores))

        result = pd.DataFrame(
            {"sentiment_score_mean": mean_scores, "news_volume": news_volumes},
            index=price_index,
        )
        result["sentiment_score_momentum"] = result["sentiment_score_mean"].diff().fillna(0.0)
        return result
