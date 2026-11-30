"""Statistical helpers for research data."""

import numpy as np
from scipy import stats


def descriptive_stats(values):
    """Summarize numeric observations, omitting NaN values."""
    x = np.asarray(values, dtype=float)
    x = x[~np.isnan(x)]
    if x.size == 0:
        return {"n": 0, "mean": np.nan, "sd": np.nan, "median": np.nan,
                "q1": np.nan, "q3": np.nan}

    return {
        "n": int(x.size),
        "mean": float(np.mean(x)),
        "sd": float(np.std(x, ddof=1)) if x.size > 1 else np.nan,
        "median": float(np.median(x)),
        "q1": float(np.quantile(x, 0.25)),
        "q3": float(np.quantile(x, 0.75)),
    }


def mean_confidence_interval(values, confidence=0.95):
    """Return (mean, lower, upper) for a two-sided t confidence interval."""
    if not 0 < confidence < 1:
        raise ValueError("Confidence must be strictly between 0 and 1.")

    x = np.asarray(values, dtype=float)
    x = x[~np.isnan(x)]
    if x.size < 2:
        raise ValueError("At least two non-missing observations are required.")
    if not np.isfinite(x).all():
        raise ValueError("Observations must be finite.")

    if np.all(x == x[0]):
        value = float(x[0])
        return value, value, value

    mean = np.mean(x)
    critical_value = stats.t.isf((1 - confidence) / 2, df=x.size - 1)
    margin = critical_value * stats.sem(x)
    return float(mean), float(mean - margin), float(mean + margin)


def independent_t_test(group1, group2, equal_var=False):
    """Run Welch's independent-samples t-test by default, omitting NaNs."""
    a = np.asarray(group1, dtype=float)
    b = np.asarray(group2, dtype=float)
    return stats.ttest_ind(a[~np.isnan(a)], b[~np.isnan(b)], equal_var=equal_var)


def paired_t_test(before, after):
    """Test the mean of after-minus-before differences for matched observations.

    The statistic is computed on ``after - before``: a positive value means
    scores were higher on average in ``after`` (e.g. post-test > pre-test).

    Supply one-dimensional inputs in matching participant order.
    A NaN in either input removes the entire pair. At least two complete
    pairs are required, and the differences must not all be identical
    (the t statistic is undefined when they have zero variance).
    Returns a SciPy result with statistic and pvalue.
    """
    before = np.asarray(before, dtype=float)
    after = np.asarray(after, dtype=float)
    if before.ndim != 1 or before.shape != after.shape:
        raise ValueError("Paired samples must be one-dimensional and have equal length.")

    complete_pairs = ~(np.isnan(before) | np.isnan(after))
    before = before[complete_pairs]
    after = after[complete_pairs]
    if before.size < 2:
        raise ValueError("At least two complete pairs are required.")
    if not (np.isfinite(before).all() and np.isfinite(after).all()):
        raise ValueError("Complete pairs must contain finite observations.")

    differences = after - before
    if np.all(differences == differences[0]):
        raise ValueError(
            "All paired differences are identical, so the t statistic is undefined."
        )
    return stats.ttest_rel(after, before)
