import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.statistics import (
    cohens_d,
    descriptive_stats,
    independent_t_test,
    mean_confidence_interval,
    ols_regression,
    pearson_correlation,
)


def test_descriptive_stats():
    result = descriptive_stats([1, 2, 3, 4])
    assert result["n"] == 4
    assert result["mean"] == pytest.approx(2.5)
    assert result["median"] == pytest.approx(2.5)


def test_nan_ignored():
    result = descriptive_stats([1, np.nan, 3])
    assert result["n"] == 2
    assert result["mean"] == pytest.approx(2)


def test_empty_input():
    result = descriptive_stats([])
    assert result["n"] == 0
    assert np.isnan(result["mean"])


def test_ci_contains_mean():
    mean, lower, upper = mean_confidence_interval([2, 3, 4, 5, 6])
    assert lower < mean < upper


def test_ci_requires_two_values():
    with pytest.raises(ValueError):
        mean_confidence_interval([5])


def test_t_test_detects_difference():
    result = independent_t_test([1, 2, 3, 4, 5], [11, 12, 13, 14, 15])
    assert result.pvalue < 0.001


def test_cohens_d_known_value():
    # Means differ by 1 and both groups have SD 1, so d = -1.
    assert cohens_d([1, 2, 3], [2, 3, 4]) == pytest.approx(-1.0)


def test_pearson_perfect_correlation_with_missing():
    result = pearson_correlation([1, 2, 3, np.nan, 5], [2, 4, 6, 8, 10])
    assert result["n"] == 4
    assert result["r"] == pytest.approx(1.0)


def test_ols_matches_simple_regression():
    rng = np.random.default_rng(0)
    x = rng.normal(size=200)
    y = 2.0 + 3.0 * x + rng.normal(size=200)
    result = ols_regression(pd.DataFrame({"x": x, "y": y}), "y", ["x"])
    slope, intercept = np.polyfit(x, y, 1)
    assert result["table"].loc["x", "coef"] == pytest.approx(slope)
    assert result["table"].loc["intercept", "coef"] == pytest.approx(intercept)
    # In simple regression R^2 equals the squared correlation.
    assert result["r2"] == pytest.approx(np.corrcoef(x, y)[0, 1] ** 2)
    # The t test on the slope matches scipy's linregress.
    assert result["table"].loc["x", "se"] == pytest.approx(stats.linregress(x, y).stderr)


def test_ols_drops_missing_and_standardizes():
    df = pd.DataFrame({"y": [1, 2, 3, 4, 5, np.nan], "a": [2, 4, 6, 8, 11, 1], "b": [1, 0, 1, 0, 1, 0]})
    result = ols_regression(df, "y", ["a", "b"], standardize=True)
    assert result["n"] == 5
    assert result["table"].loc["intercept", "coef"] == pytest.approx(0, abs=1e-12)


def test_ols_rejects_collinear_predictors():
    df = pd.DataFrame({"y": [1, 2, 3, 4], "a": [1, 2, 3, 4], "b": [2, 4, 6, 8]})
    with pytest.raises(ValueError):
        ols_regression(df, "y", ["a", "b"])
