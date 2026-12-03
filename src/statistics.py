"""Statistical helpers that drop missing values (NaN) before computing."""

import numpy as np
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
