import pytest

from infrastructure.sentiment.nlp.composite_sentiment_analyzer import CompositeSentimentAnalyzer
from infrastructure.sentiment.nlp.loughran_mcdonald_analyzer import LoughranMcDonaldAnalyzer
from infrastructure.sentiment.nlp.vader_analyzer import VaderAnalyzer


class TestLoughranMcDonaldAnalyzer:
    def test_recognizes_formal_negative_financial_language(self):
        analyzer = LoughranMcDonaldAnalyzer()
        result = analyzer.analyze(
            "The company disclosed material weakness and going concern doubt amid litigation"
        )
        assert result.polarity < 0
        assert result.confidence > 0

    def test_recognizes_formal_positive_financial_language(self):
        analyzer = LoughranMcDonaldAnalyzer()
        result = analyzer.analyze("Strong profit growth and record revenue exceeded expectations")
        assert result.polarity > 0
        assert result.confidence > 0

    def test_zero_confidence_when_no_recognized_vocabulary(self):
        analyzer = LoughranMcDonaldAnalyzer()
        result = analyzer.analyze("The weather today is pleasant and sunny")
        assert result.confidence == 0.0
        assert result.polarity == 0.0


class TestVaderAnalyzer:
    def test_recognizes_informal_positive_headline(self):
        analyzer = VaderAnalyzer()
        result = analyzer.analyze("Stock soars as investors cheer blowout earnings")
        assert result.polarity > 0

    def test_recognizes_informal_negative_headline(self):
        analyzer = VaderAnalyzer()
        result = analyzer.analyze("Shares plunge amid fears of a brutal downturn")
        assert result.polarity < 0

    def test_neutral_text_has_low_polarity(self):
        analyzer = VaderAnalyzer()
        result = analyzer.analyze("The company will report quarterly results on Tuesday")
        assert abs(result.polarity) < 0.3


class TestCompositeSentimentAnalyzer:
    def test_rejects_empty_analyzer_list(self):
        with pytest.raises(ValueError, match="al menos un analizador"):
            CompositeSentimentAnalyzer(analyzers=[])

    def test_leans_on_vader_for_informal_headline_lm_does_not_recognize(self):
        """'Surges' no está en el vocabulario de LM (confidence=0 ahí),
        así que el resultado final debe apoyarse casi enteramente en VADER."""
        composite = CompositeSentimentAnalyzer([LoughranMcDonaldAnalyzer(), VaderAnalyzer()])
        vader_only = VaderAnalyzer().analyze("Apple stock surges after record earnings beat")
        composite_result = composite.analyze("Apple stock surges after record earnings beat")

        assert composite_result.polarity == pytest.approx(vader_only.polarity, abs=0.05)

    def test_leans_on_lm_for_formal_text_vader_does_not_recognize(self):
        composite = CompositeSentimentAnalyzer([LoughranMcDonaldAnalyzer(), VaderAnalyzer()])
        result = composite.analyze("The company reported a material impairment and going concern doubt")
        assert result.polarity < 0
        assert result.confidence > 0

    def test_no_signal_from_either_analyzer_returns_zero_with_zero_confidence(self):
        composite = CompositeSentimentAnalyzer([LoughranMcDonaldAnalyzer(), VaderAnalyzer()])
        result = composite.analyze("xyz qwerty asdf")
        assert result.polarity == 0.0
        assert result.confidence == 0.0
        assert result.method == "composite(no_signal)"
