import pytest

from core.value_objects.probability_distribution import ConfidenceInterval, ProbabilityDistribution


class TestProbabilityDistribution:
    def test_valid_distribution_is_created(self):
        dist = ProbabilityDistribution(prob_up=0.4, prob_down=0.35, prob_sideways=0.25)
        assert dist.prob_up == 0.4

    def test_probabilities_must_sum_to_one(self):
        with pytest.raises(ValueError, match="deben sumar 1.0"):
            ProbabilityDistribution(prob_up=0.5, prob_down=0.5, prob_sideways=0.5)

    def test_probability_out_of_range_rejected(self):
        with pytest.raises(ValueError):
            ProbabilityDistribution(prob_up=1.5, prob_down=-0.3, prob_sideways=-0.2)

    def test_dominant_scenario_returns_highest_probability(self):
        dist = ProbabilityDistribution(prob_up=0.6, prob_down=0.2, prob_sideways=0.2)
        assert dist.dominant_scenario == "up"

    def test_low_confidence_flag_when_probabilities_are_close(self):
        dist = ProbabilityDistribution(prob_up=0.35, prob_down=0.33, prob_sideways=0.32)
        assert dist.is_low_confidence is True

    def test_not_low_confidence_when_clear_winner(self):
        dist = ProbabilityDistribution(prob_up=0.7, prob_down=0.2, prob_sideways=0.1)
        assert dist.is_low_confidence is False

    def test_tolerance_allows_small_floating_point_error(self):
        # 0.333333 * 3 no suma exactamente 1.0 por redondeo flotante
        dist = ProbabilityDistribution(prob_up=0.3334, prob_down=0.3333, prob_sideways=0.3333)
        assert dist.dominant_scenario == "up"


class TestConfidenceInterval:
    def test_valid_interval(self):
        ci = ConfidenceInterval(lower=0.3, upper=0.5)
        assert ci.level == 0.95

    def test_lower_greater_than_upper_rejected(self):
        with pytest.raises(ValueError, match="límite inferior"):
            ConfidenceInterval(lower=0.6, upper=0.4)
