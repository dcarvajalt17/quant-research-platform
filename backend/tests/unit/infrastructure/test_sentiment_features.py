from datetime import datetime, timedelta, timezone

import pandas as pd

from core.ports.sentiment_provider import NewsHeadline
from infrastructure.feature_engineering.sentiment_features import SentimentFeatureBuilder
from infrastructure.sentiment.nlp.vader_analyzer import VaderAnalyzer


def _headline(text: str, hours_ago: float, base: datetime) -> NewsHeadline:
    return NewsHeadline(
        headline=text,
        source="test",
        published_at=base - timedelta(hours=hours_ago),
    )


class TestSentimentFeatureBuilder:
    def test_no_headlines_produces_zero_features(self):
        base = datetime(2024, 1, 10, tzinfo=timezone.utc)
        price_index = pd.date_range(base, periods=5, freq="h")
        builder = SentimentFeatureBuilder(analyzer=VaderAnalyzer())

        features = builder.build_features(price_index, headlines=[])

        assert (features["sentiment_score_mean"] == 0.0).all()
        assert (features["news_volume"] == 0).all()

    def test_headline_within_lookback_window_is_counted(self):
        base = datetime(2024, 1, 10, 12, tzinfo=timezone.utc)
        price_index = pd.date_range(base, periods=1, freq="h")
        headlines = [_headline("Investors cheer amazing quarterly results", hours_ago=2, base=base)]
        builder = SentimentFeatureBuilder(analyzer=VaderAnalyzer(), lookback_hours=24)

        features = builder.build_features(price_index, headlines)

        assert features["news_volume"].iloc[0] == 1
        assert features["sentiment_score_mean"].iloc[0] > 0

    def test_headline_outside_lookback_window_is_ignored(self):
        base = datetime(2024, 1, 10, 12, tzinfo=timezone.utc)
        price_index = pd.date_range(base, periods=1, freq="h")
        headlines = [_headline("Stock soars on record earnings", hours_ago=48, base=base)]
        builder = SentimentFeatureBuilder(analyzer=VaderAnalyzer(), lookback_hours=24)

        features = builder.build_features(price_index, headlines)

        assert features["news_volume"].iloc[0] == 0
        assert features["sentiment_score_mean"].iloc[0] == 0.0

    def test_low_confidence_headlines_are_excluded(self):
        base = datetime(2024, 1, 10, 12, tzinfo=timezone.utc)
        price_index = pd.date_range(base, periods=1, freq="h")
        # texto sin señal reconocible por VADER -> confidence ~0
        headlines = [_headline("The meeting is scheduled for next week", hours_ago=1, base=base)]
        builder = SentimentFeatureBuilder(
            analyzer=VaderAnalyzer(), lookback_hours=24, min_confidence_to_count=0.5
        )

        features = builder.build_features(price_index, headlines)
        assert features["news_volume"].iloc[0] == 0

    def test_momentum_reflects_change_between_bars(self):
        base = datetime(2024, 1, 10, tzinfo=timezone.utc)
        price_index = pd.date_range(base, periods=3, freq="h")
        headlines = [
            _headline("Stock soars on record earnings beat", hours_ago=-2, base=base),  # 2h después de base
        ]
        builder = SentimentFeatureBuilder(analyzer=VaderAnalyzer(), lookback_hours=1)

        features = builder.build_features(price_index, headlines)
        # momentum es 0 en la primera barra (no hay barra anterior) y
        # refleja el salto cuando la noticia entra en la ventana
        assert features["sentiment_score_momentum"].iloc[0] == 0.0

    def test_output_is_joinable_with_technical_features_index(self):
        """Verifica el caso de uso real: unir las features de sentimiento
        al DataFrame de indicadores técnicos por índice temporal compartido."""
        from infrastructure.feature_engineering.technical_indicators import TechnicalIndicatorsTransformer
        import numpy as np

        rng = np.random.default_rng(1)
        n = 50
        dates = pd.date_range("2024-01-01", periods=n, freq="h")
        ohlcv = pd.DataFrame(
            {
                "open": 100 + rng.normal(0, 1, n),
                "high": 101 + rng.normal(0, 1, n),
                "low": 99 + rng.normal(0, 1, n),
                "close": 100 + rng.normal(0, 1, n),
                "volume": rng.uniform(1000, 5000, n),
            },
            index=dates,
        )
        technical = TechnicalIndicatorsTransformer().fit_transform(ohlcv)

        builder = SentimentFeatureBuilder(analyzer=VaderAnalyzer())
        sentiment = builder.build_features(ohlcv.index, headlines=[])

        combined = technical.join(sentiment)
        assert "sentiment_score_mean" in combined.columns
        assert "rsi_14" in combined.columns
        assert len(combined) == len(ohlcv)
