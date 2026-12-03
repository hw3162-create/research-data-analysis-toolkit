"""Statistical helpers that drop missing values (NaN) before computing."""

import numpy as np
import pandas as pd
from scipy import stats


def _clean(values) -> np.ndarray:
    """Convert input to a float array and drop NaN values."""
    x = np.asarray(values, dtype=float)
    return x[~np.isnan(x)]


def descriptive_stats(values) -> dict:
    """Return n, mean, sample SD, median, Q1 and Q3."""
    x = _clean(values)
    if x.size == 0:
        return {"n": 0, "mean": np.nan, "sd": np.nan, "median": np.nan, "q1": np.nan, "q3": np.nan}

    return {
        "n": int(x.size),
        "mean": float(np.mean(x)),
        "sd": float(np.std(x, ddof=1)) if x.size > 1 else np.nan,
        "median": float(np.median(x)),
        "q1": float(np.quantile(x, 0.25)),
        "q3": float(np.quantile(x, 0.75)),
    }


def mean_confidence_interval(values, confidence: float = 0.95):
    """Return (mean, lower, upper) using the t distribution."""
    x = _clean(values)
    if x.size < 2:
        raise ValueError("At least two non-missing observations are required.")

    mean = np.mean(x)
    lower, upper = stats.t.interval(confidence, df=x.size - 1, loc=mean, scale=stats.sem(x))
    return float(mean), float(lower), float(upper)


def independent_t_test(group1, group2, equal_var: bool = False):
    """Two-sample t test. Uses Welch's test unless ``equal_var=True``."""
    return stats.ttest_ind(_clean(group1), _clean(group2), equal_var=equal_var)


def cohens_d(group1, group2) -> float:
    """Cohen's d effect size (group1 minus group2) using the pooled SD."""
    a, b = _clean(group1), _clean(group2)
    if a.size < 2 or b.size < 2:
        raise ValueError("Each group needs at least two non-missing observations.")

    pooled_var = ((a.size - 1) * a.var(ddof=1) + (b.size - 1) * b.var(ddof=1)) / (a.size + b.size - 2)
    return float((a.mean() - b.mean()) / np.sqrt(pooled_var))


def pearson_correlation(x, y) -> dict:
    """Pearson r and p value, using only rows where both x and y are present."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = ~(np.isnan(x) | np.isnan(y))
    if mask.sum() < 3:
        raise ValueError("At least three complete pairs are required.")

    r, p_value = stats.pearsonr(x[mask], y[mask])
    return {"n": int(mask.sum()), "r": float(r), "p_value": float(p_value)}


def ols_regression(df, outcome: str, predictors: list, standardize: bool = False) -> dict:
    """Ordinary least squares regression of ``outcome`` on ``predictors``.

    Predictors must be numeric (encode yes/no columns as 0/1 first). Rows with a
    missing value in any used column are dropped. With ``standardize=True`` all
    variables are converted to z-scores first, so slopes are standardized betas
    that can be compared across predictors.

    Returns a dict with ``table`` (coef, se, t, p, ci_low, ci_high per term),
    ``n``, ``r2`` and ``adj_r2``.
    """
    data = df[[outcome, *predictors]].astype(float).dropna()
    if standardize:
        data = (data - data.mean()) / data.std(ddof=1)

    y = data[outcome].to_numpy()
    X = np.column_stack([np.ones(len(data)), data[predictors].to_numpy()])
    n, k = X.shape
    if n <= k:
        raise ValueError("Need more observations than model terms.")
    if np.linalg.matrix_rank(X) < k:
        raise ValueError("Predictors are perfectly collinear.")

    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    residuals = y - X @ coef
    df_resid = n - k
    sigma2 = residuals @ residuals / df_resid
    se = np.sqrt(np.diag(sigma2 * np.linalg.inv(X.T @ X)))
    t_values = coef / se
    p_values = 2 * stats.t.sf(np.abs(t_values), df_resid)
    t_crit = stats.t.ppf(0.975, df_resid)

    r2 = 1 - (residuals @ residuals) / ((y - y.mean()) @ (y - y.mean()))
    table = pd.DataFrame(
        {
            "coef": coef,
            "se": se,
            "t": t_values,
            "p": p_values,
            "ci_low": coef - t_crit * se,
            "ci_high": coef + t_crit * se,
        },
        index=["intercept", *predictors],
    )
    return {"table": table, "n": int(n), "r2": float(r2), "adj_r2": float(1 - (1 - r2) * (n - 1) / df_resid)}


def logistic_regression(df, outcome: str, predictors: list, standardize: bool = False,
                        max_iter: int = 100, tol: float = 1e-10) -> dict:
    """Logistic regression of a 0/1 ``outcome`` on ``predictors``, fitted by maximum likelihood (IRLS).

    Rows with a missing value in any used column are dropped. With ``standardize=True`` each
    predictor is converted to a z-score first, so odds ratios are per standard deviation.

    Returns a dict with ``table`` (coef, se, z, p, ci_low, ci_high, odds_ratio, or_ci_low,
    or_ci_high per term), ``n``, ``events``, ``log_likelihood``, ``mcfadden_r2``, ``iterations``,
    and what ``predict_logistic`` needs to score new rows.
    """
    data = df[[outcome, *predictors]].astype(float).dropna()
    y = data[outcome].to_numpy()
    if not set(np.unique(y)) <= {0.0, 1.0}:
        raise ValueError("The outcome must be coded 0/1.")

    means = data[predictors].mean()
    sds = data[predictors].std(ddof=1)
    if standardize:
        if (sds == 0).any():
            raise ValueError("A predictor has no variation, so it cannot be standardized.")
        x = (data[predictors] - means) / sds
    else:
        x = data[predictors]
    X = np.column_stack([np.ones(len(data)), x.to_numpy()])
    n, k = X.shape
    if np.linalg.matrix_rank(X) < k:
        raise ValueError("Predictors are perfectly collinear.")

    coef = np.zeros(k)
    for iteration in range(1, max_iter + 1):
        p = 1 / (1 + np.exp(-(X @ coef)))
        w = np.clip(p * (1 - p), 1e-12, None)
        step = np.linalg.solve(X.T @ (X * w[:, None]), X.T @ (y - p))
        coef = coef + step
        if np.max(np.abs(step)) < tol:
            break
    else:
        raise RuntimeError("Did not converge; the outcome may be perfectly separated by a predictor.")

    p = np.clip(1 / (1 + np.exp(-(X @ coef))), 1e-15, 1 - 1e-15)
    w = p * (1 - p)
    se = np.sqrt(np.diag(np.linalg.inv(X.T @ (X * w[:, None]))))
    z = coef / se
    z_crit = stats.norm.ppf(0.975)
    log_lik = float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))
    p0 = y.mean()
    null_log_lik = float(len(y) * (p0 * np.log(p0) + (1 - p0) * np.log(1 - p0)))

    table = pd.DataFrame(
        {
            "coef": coef,
            "se": se,
            "z": z,
            "p": 2 * stats.norm.sf(np.abs(z)),
            "ci_low": coef - z_crit * se,
            "ci_high": coef + z_crit * se,
        },
        index=["intercept", *predictors],
    )
    table["odds_ratio"] = np.exp(table["coef"])
    table["or_ci_low"] = np.exp(table["ci_low"])
    table["or_ci_high"] = np.exp(table["ci_high"])
    return {
        "table": table,
        "n": int(n),
        "events": int(y.sum()),
        "log_likelihood": log_lik,
        "mcfadden_r2": 1 - log_lik / null_log_lik,
        "iterations": iteration,
        "predictors": list(predictors),
        "standardize": standardize,
        "means": means,
        "sds": sds,
    }


def predict_logistic(model: dict, df) -> np.ndarray:
    """Predicted probabilities from a ``logistic_regression`` result for the rows of ``df``.

    Standardized models reuse the means and SDs of the data they were fitted on, so new
    data are scaled the same way. Rows with a missing predictor get NaN.
    """
    x = df[model["predictors"]].astype(float)
    if model["standardize"]:
        x = (x - model["means"]) / model["sds"]
    coef = model["table"]["coef"].to_numpy()
    eta = coef[0] + x.to_numpy() @ coef[1:]
    return 1 / (1 + np.exp(-eta))


def roc_auc(y_true, scores) -> float:
    """Area under the ROC curve: the chance that a random positive case scores above a random
    negative one (ties count half). 0.5 is no better than chance, 1.0 is perfect ranking."""
    y = np.asarray(y_true, dtype=float)
    s = np.asarray(scores, dtype=float)
    keep = ~(np.isnan(y) | np.isnan(s))
    y, s = y[keep], s[keep]
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("Need at least one positive and one negative case.")
    ranks = stats.rankdata(s)
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
