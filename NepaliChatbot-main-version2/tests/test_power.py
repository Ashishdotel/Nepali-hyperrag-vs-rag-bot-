import math

from evaluation.power_analysis import achieved_power, required_n


def test_required_n_matches_textbook_value():
    # d/s = 0.5, alpha 0.05, power 0.8 -> about 31.4 pairs
    assert abs(required_n(0.1, 0.2, 0.05, 0.8) - 31.4) < 0.2
    assert math.isinf(required_n(0.0, 0.3, 0.05, 0.8))


def test_power_at_required_n_is_the_target():
    n = required_n(0.05, 0.3, 0.025, 0.8)
    assert abs(achieved_power(0.05, 0.3, math.ceil(n), 0.025) - 0.8) < 0.01
