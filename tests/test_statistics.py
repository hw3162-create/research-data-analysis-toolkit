import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.optimize import minimize

from src.statistics import (
    cohens_d,
    descriptive_stats,
    independent_t_test,
    logistic_regression,
    mean_confidence_interval,
    ols_regression,
    pearson_correlation,
    predict_logistic,
    roc_auc,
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


def _simulated_logistic(n=2000, seed=1):
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.binomial(1, 0.4, size=n)
    p = 1 / (1 + np.exp(-(-0.5 + 1.2 * x1 - 0.8 * x2)))
    return pd.DataFrame({"y": rng.binomial(1, p), "x1": x1, "x2": x2})


def test_logistic_matches_direct_likelihood_maximization():
    df = _simulated_logistic()
    result = logistic_regression(df, "y", ["x1", "x2"])
    X = np.column_stack([np.ones(len(df)), df[["x1", "x2"]].to_numpy()])
    y = df["y"].to_numpy()

    def negative_log_likelihood(b):
        eta = X @ b
        return np.sum(np.logaddexp(0, eta) - y * eta)

    direct = minimize(negative_log_likelihood, np.zeros(3), method="BFGS").x
    np.testing.assert_allclose(result["table"]["coef"].to_numpy(), direct, atol=1e-4)
    # Recovers the simulated effects within sampling error.
    assert result["table"].loc["x1", "ci_low"] < 1.2 < result["table"].loc["x1", "ci_high"]
    assert result["table"].loc["x2", "odds_ratio"] == pytest.approx(np.exp(result["table"].loc["x2", "coef"]))
    assert 0 < result["mcfadden_r2"] < 1


def test_logistic_standard_errors_match_numerical_hessian():
    df = _simulated_logistic(n=500, seed=2)
    result = logistic_regression(df, "y", ["x1", "x2"])
    X = np.column_stack([np.ones(len(df)), df[["x1", "x2"]].to_numpy()])
    p = 1 / (1 + np.exp(-(X @ result["table"]["coef"].to_numpy())))
    hessian = X.T @ (X * (p * (1 - p))[:, None])
    np.testing.assert_allclose(result["table"]["se"].to_numpy(), np.sqrt(np.diag(np.linalg.inv(hessian))))


def test_standardized_and_raw_models_give_same_predictions():
    df = _simulated_logistic(n=300, seed=3)
    raw = logistic_regression(df, "y", ["x1", "x2"])
    std = logistic_regression(df, "y", ["x1", "x2"], standardize=True)
    np.testing.assert_allclose(predict_logistic(raw, df), predict_logistic(std, df), atol=1e-8)


def test_logistic_rejects_non_binary_outcome():
    df = pd.DataFrame({"y": [0, 1, 2, 1], "x": [1.0, 2.0, 3.0, 4.0]})
    with pytest.raises(ValueError):
        logistic_regression(df, "y", ["x"])


def test_logistic_reports_perfect_separation():
    df = pd.DataFrame({"y": [0, 0, 0, 1, 1, 1], "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]})
    with pytest.raises(RuntimeError):
        logistic_regression(df, "y", ["x"], max_iter=50)


def test_roc_auc_known_values():
    assert roc_auc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == pytest.approx(0.75)
    assert roc_auc([0, 1], [0.5, 0.5]) == pytest.approx(0.5)
    assert roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
