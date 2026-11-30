import numpy as np
import pytest
from src.statistics import descriptive_stats, mean_confidence_interval


def test_descriptive_stats():
    result = descriptive_stats([1, 2, 3, 4])
    assert result["n"] == 4
    assert result["mean"] == pytest.approx(2.5)
    assert result["median"] == pytest.approx(2.5)


def test_descriptive_stats_ignores_nan():
    result = descriptive_stats([1, np.nan, 3])
    assert result["n"] == 2
    assert result["mean"] == pytest.approx(2)


def test_confidence_interval_contains_mean():
    mean, lower, upper = mean_confidence_interval([2, 3, 4, 5, 6])
    assert lower < mean < upper


def test_ci_requires_two_values():
    with pytest.raises(ValueError):
        mean_confidence_interval([5])
