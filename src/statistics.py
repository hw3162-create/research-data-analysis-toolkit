"""Statistical helper functions."""
from scipy import stats
import numpy as np


def descriptive_stats(values):
    """Calculate n, mean, SD, median, and quartiles for numeric values."""
    x = np.asarray(values, dtype=float)
    x = x[~np.isnan(x)]
    if x.size == 0:
        return {"n": 0, "mean": np.nan, "sd": np.nan, "median": np.nan,
                "q1": np.nan, "q3": np.nan}
    return {"n": int(x.size), "mean": float(np.mean(x)),
            "sd": float(np.std(x, ddof=1)) if x.size > 1 else np.nan,
            "median": float(np.median(x)), "q1": float(np.quantile(x, .25)),
            "q3": float(np.quantile(x, .75))}


def mean_confidence_interval(values, confidence=0.95):
    """Return (mean, lower, upper) using a t confidence interval."""
    x = np.asarray(values, dtype=float)
    x = x[~np.isnan(x)]
    if x.size < 2:
        raise ValueError("At least two non-missing observations are required.")
    mean = np.mean(x)
    se = stats.sem(x)
    lower, upper = stats.t.interval(confidence, df=x.size - 1, loc=mean, scale=se)
    return float(mean), float(lower), float(upper)


def independent_t_test(group1, group2, equal_var=False):
    """Welch's independent-samples t-test by default."""
    a, b = np.asarray(group1, dtype=float), np.asarray(group2, dtype=float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    return stats.ttest_ind(a, b, equal_var=equal_var)
