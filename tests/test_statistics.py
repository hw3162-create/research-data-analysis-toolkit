import numpy as np
import pytest
from scipy import stats

from src.statistics import descriptive_stats, mean_confidence_interval, paired_t_test


def test_descriptive_stats():
    result = descriptive_stats([1, 2, 3, 4])
    assert result["n"] == 4
    assert result["mean"] == pytest.approx(2.5)


def test_nan_ignored():
    result = descriptive_stats([1, np.nan, 3])
    assert result["n"] == 2
    assert result["mean"] == pytest.approx(2)


def test_ci():
    values = [2, 3, 4, 5, 6]
    mean, lower, upper = mean_confidence_interval(values)
    expected = stats.t.interval(0.95, df=4, loc=4, scale=stats.sem(values))
    assert mean == pytest.approx(4)
    assert (lower, upper) == pytest.approx(expected)


def test_ci_minimum():
    with pytest.raises(ValueError, match="At least two"):
        mean_confidence_interval([5])


def test_ci_constant_sample():
    assert mean_confidence_interval([3, np.nan, 3]) == (3, 3, 3)


@pytest.mark.parametrize("confidence", [0, 1, np.nan])
def test_ci_invalid_confidence(confidence):
    with pytest.raises(ValueError, match="Confidence"):
        mean_confidence_interval([1, 2], confidence=confidence)


def test_ci_rejects_infinity():
    with pytest.raises(ValueError, match="finite"):
        mean_confidence_interval([1, np.inf])


def test_paired_t_test_omits_entire_incomplete_pairs():
    result = paired_t_test([1, np.nan, 99, 5, 6], [3, 88, np.nan, 6, 10])
    expected = stats.ttest_rel([3, 6, 10], [1, 5, 6])
    assert result.statistic == pytest.approx(expected.statistic)
    assert result.pvalue == pytest.approx(expected.pvalue)


def test_paired_t_test_positive_when_after_is_higher():
    pre = [65, 71, 74, 80, 68]
    post = [72, 73, 79, 79, 74]
    assert paired_t_test(pre, post).statistic > 0
    assert paired_t_test(post, pre).statistic < 0


@pytest.mark.parametrize(
    ("before", "after", "message"),
    [
        ([1, 2], [1], "equal length"),
        ([[1, 2]], [[2, 3]], "one-dimensional"),
        ([np.nan, 2], [1, 2], "complete pairs"),
        ([1, np.inf], [2, 3], "finite"),
        ([1, 2, 3], [4, 5, 6], "identical"),
        ([1, 2, 3], [1, 2, 3], "identical"),
    ],
)
def test_paired_t_test_rejects_invalid_samples(before, after, message):
    with pytest.raises(ValueError, match=message):
        paired_t_test(before, after)
