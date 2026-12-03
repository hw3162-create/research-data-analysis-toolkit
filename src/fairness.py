"""Check how a risk model performs for different groups of students.

A model can rank students well overall and still treat groups differently. With one cut-off
for everyone, ``group_metrics`` shows, for each group:

- how well the model ranks students within the group (AUC)
- how many are flagged, and how many of the truly at-risk students are flagged (true
  positive rate) or wrongly flagged (false positive rate)
- how many of the flagged students really were at risk (precision)
- whether predicted risk matches the observed rate (calibration gap)

Different fairness definitions ask for different things to be equal across groups (for
example equal error rates, or equally accurate predicted risks), and when groups have
different base rates they generally cannot all hold at once. The table shows all of them
so the trade-off is visible.
"""

import numpy as np
import pandas as pd

from src.statistics import roc_auc

_CI_METRICS = ["auc", "tpr", "fpr"]


def _metrics(y: np.ndarray, scores: np.ndarray, flagged: np.ndarray) -> dict:
    positives, negatives = y == 1, y == 0
    both_classes = positives.any() and negatives.any()
    return {
        "n": len(y),
        "base_rate": y.mean(),
        "mean_predicted": scores.mean(),
        "calibration_gap": scores.mean() - y.mean(),
        "auc": roc_auc(y, scores) if both_classes else np.nan,
        "flag_rate": flagged.mean(),
        "tpr": flagged[positives].mean() if positives.any() else np.nan,
        "fpr": flagged[negatives].mean() if negatives.any() else np.nan,
        "precision": y[flagged].mean() if flagged.any() else np.nan,
    }


def group_metrics(y_true, scores, groups, threshold: float, n_boot: int = 0, seed: int = 0,
                  confidence: float = 0.95) -> pd.DataFrame:
    """Performance of a risk score, overall and for each group, at one shared threshold.

    Parameters
    ----------
    y_true : 0/1 outcomes (1 = at risk).
    scores : predicted risks (probabilities); students with ``score >= threshold`` are flagged.
    groups : group label for each student. Missing labels form their own group, "missing".
    threshold : the cut-off, the same for every group.
    n_boot : if > 0, add percentile bootstrap CIs (resampling students within each group)
        for AUC, true positive rate and false positive rate.

    Returns a DataFrame with one row per group plus an "all" row:
    n, base_rate, mean_predicted, calibration_gap (predicted minus observed), auc,
    flag_rate, tpr (share of at-risk students flagged), fpr (share of the others flagged),
    precision (share of flagged students who were at risk), and ``<metric>_ci_low/high``.
    """
    y = np.asarray(y_true, dtype=float)
    s = np.asarray(scores, dtype=float)
    g = pd.Series(groups).astype(object).where(pd.notna(groups), "missing").to_numpy()
    if not (len(y) == len(s) == len(g)):
        raise ValueError("y_true, scores and groups must have the same length.")
    if len(y) == 0:
        raise ValueError("No observations.")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("y_true must contain only 0 and 1.")
    if np.isnan(s).any():
        raise ValueError("scores contain missing values.")

    rng = np.random.default_rng(seed)
    alpha = (1 - confidence) / 2
    labels = ["all"] + list(pd.unique(g))
    rows = []
    for label in labels:
        mask = np.ones(len(y), bool) if label == "all" else g == label
        yy, ss = y[mask], s[mask]
        row = {"group": label, **_metrics(yy, ss, ss >= threshold)}
        if n_boot > 0:
            draws = {m: [] for m in _CI_METRICS}
            for _ in range(n_boot):
                idx = rng.integers(0, len(yy), len(yy))
                result = _metrics(yy[idx], ss[idx], ss[idx] >= threshold)
                for m in _CI_METRICS:
                    draws[m].append(result[m])
            for m in _CI_METRICS:
                values = np.asarray(draws[m])
                values = values[~np.isnan(values)]
                low, high = np.quantile(values, [alpha, 1 - alpha]) if len(values) else (np.nan, np.nan)
                row[f"{m}_ci_low"], row[f"{m}_ci_high"] = low, high
        rows.append(row)
    return pd.DataFrame(rows).set_index("group")


def gap_with_ci(y_true, scores, groups, threshold: float, group_a, group_b, metric: str = "tpr",
                n_boot: int = 1000, seed: int = 0, confidence: float = 0.95) -> dict:
    """Difference in one metric between two groups (``group_a`` minus ``group_b``), with a
    percentile bootstrap CI from resampling students within each group."""
    y = np.asarray(y_true, dtype=float)
    s = np.asarray(scores, dtype=float)
    g = pd.Series(groups).astype(object).where(pd.notna(groups), "missing").to_numpy()
    masks = {name: g == name for name in (group_a, group_b)}
    for name, mask in masks.items():
        if not mask.any():
            raise ValueError(f"No observations in group {name!r}.")

    def value(mask, idx=None):
        yy, ss = y[mask], s[mask]
        if idx is not None:
            yy, ss = yy[idx], ss[idx]
        return _metrics(yy, ss, ss >= threshold)[metric]

    if metric not in ("base_rate", "mean_predicted", "calibration_gap", "auc", "flag_rate", "tpr", "fpr",
                      "precision"):
        raise ValueError(f"Unknown metric {metric!r}.")
    estimate = value(masks[group_a]) - value(masks[group_b])
    rng = np.random.default_rng(seed)
    n_a, n_b = masks[group_a].sum(), masks[group_b].sum()
    diffs = np.array([value(masks[group_a], rng.integers(0, n_a, n_a)) -
                      value(masks[group_b], rng.integers(0, n_b, n_b)) for _ in range(n_boot)])
    diffs = diffs[~np.isnan(diffs)]
    alpha = (1 - confidence) / 2
    low, high = np.quantile(diffs, [alpha, 1 - alpha])
    return {"metric": metric, "group_a": group_a, "group_b": group_b, "difference": estimate,
            "ci_low": low, "ci_high": high}
