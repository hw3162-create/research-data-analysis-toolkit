"""Create the OULAD early-warning and fairness SVG figures shown in the README.

Needs the OULAD zip in data/ (or downloads it from UCI, about 45 MB). Usage from the repository root:
    python reports/make_oulad_figures.py
"""

import importlib.util
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter, NullLocator
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.fairness import group_metrics  # noqa: E402
from src.oulad import (  # noqa: E402
    BACKGROUND,
    EDUCATION_GROUPS,
    ENGAGEMENT,
    IMD_QUINTILES,
    MODULE_DUMMIES,
    add_fairness_groups,
    build_early_warning_features,
    load_oulad,
    prepare_model_data,
)
from src.statistics import logistic_regression, predict_logistic, roc_auc  # noqa: E402

# Reuse the SVG settings and minified save() of the UCI figure script.
_spec = importlib.util.spec_from_file_location("make_figures", ROOT / "reports" / "make_figures.py")
_figures = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_figures)
save = _figures.save

MODELS = {
    "A: background": MODULE_DUMMIES + BACKGROUND,
    "B: background + engagement": MODULE_DUMMIES + BACKGROUND + ENGAGEMENT,
    "C: engagement only": MODULE_DUMMIES + ENGAGEMENT,
}
LABELS = {
    "imd_level_z": "Area deprivation level\n(per SD, higher = less deprived)",
    "imd_missing": "Deprivation band missing",
    "education_level_z": "Prior education level (per SD)",
    "studied_credits_z": "Credits studied (per SD)",
    "log_clicks_z": "VLE clicks, log (per SD)",
    "active_days_z": "Active days (per SD)",
    "missed_early_assessment": "Missed an early assignment",
    "early_score_filled_z": "Early assignment score (per SD)",
}


def risk_by_clicks(df):
    quintile = pd.qcut(df["clicks"].rank(method="first"), 5, labels=["Q1\nlowest", "Q2", "Q3", "Q4", "Q5\nhighest"])
    rates = df.groupby(quintile, observed=True)["at_risk"].mean() * 100
    fig, ax = plt.subplots()
    bars = ax.bar(rates.index.astype(str), rates.to_numpy(), color="tab:blue")
    ax.bar_label(bars, fmt="%.0f%%", padding=2)
    ax.set(title="Share who later failed or withdrew, by VLE clicks in weeks 1-4",
           xlabel="Quintile of clicks before day 28", ylabel="Failed or withdrew (%)", ylim=(0, 75))
    fig.tight_layout()
    return fig


def roc_curves(test, scores):
    fig, ax = plt.subplots(figsize=(5, 4.6))
    y = test["at_risk"].to_numpy()
    for name, s in scores.items():
        thresholds = np.quantile(s, np.linspace(0, 1, 101))[::-1]   # 101 points keep the file small
        tpr = [(s[y == 1] >= t).mean() for t in thresholds]
        fpr = [(s[y == 0] >= t).mean() for t in thresholds]
        ax.plot([0, *fpr, 1], [0, *tpr, 1], label=f"{name} (AUC {roc_auc(y, s):.2f})")
    ax.plot([0, 1], [0, 1], color="grey", linewidth=0.8, linestyle="--")
    ax.set(title="Test cohort 2014J: ROC curves", xlabel="False positive rate", ylabel="True positive rate",
           xlim=(0, 1), ylim=(0, 1))
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    return fig


def odds_ratio_plot(model):
    terms = BACKGROUND + ENGAGEMENT
    table = model["table"].loc[terms]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    y = range(len(terms))
    colors = ["tab:gray"] * len(BACKGROUND) + ["tab:blue"] * len(ENGAGEMENT)
    for i, term in enumerate(terms):
        row = table.loc[term]
        ax.plot([row["or_ci_low"], row["or_ci_high"]], [i, i], color=colors[i], linewidth=2)
        ax.plot(row["odds_ratio"], i, "o", color=colors[i])
    ax.axvline(1, color="grey", linewidth=0.8)
    ax.set_xscale("log")
    ax.set_xticks([0.5, 1, 2, 4, 8])
    ax.set_xticklabels(["0.5", "1", "2", "4", "8"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks(list(y))
    ax.set_yticklabels([LABELS[t] for t in terms], fontsize=8)
    ax.invert_yaxis()
    ax.set(title="Model B: odds of failing or withdrawing\n(gray = background, blue = early engagement)",
           xlabel="Odds ratio with 95% CI (log scale)")
    fig.tight_layout()
    return fig


FAIRNESS_MODELS = {"B: background + engagement": "tab:orange", "C: engagement only": "tab:green"}
GROUPINGS = [("imd_quintile", IMD_QUINTILES, "Area deprivation (IMD)"),
             ("education_group", EDUCATION_GROUPS, "Prior education")]


def _fairness_tables(test, scores):
    """group_metrics for each grouping and model, with the top 20% of each model flagged."""
    tables = {}
    for name in FAIRNESS_MODELS:
        threshold = np.quantile(scores[name], 0.8)
        for column, order, _ in GROUPINGS:
            table = group_metrics(test["at_risk"], scores[name], test[column], threshold, n_boot=500, seed=0)
            tables[name, column] = table.loc[order]
    return tables


def fairness_tpr(tables):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.9), sharex=True)
    for ax, (column, order, title) in zip(axes, GROUPINGS):
        for k, (name, color) in enumerate(FAIRNESS_MODELS.items()):
            t = tables[name, column]
            y = np.arange(len(order)) + (k - 0.5) * 0.25
            ax.errorbar(t["tpr"] * 100, y, xerr=[(t["tpr"] - t["tpr_ci_low"]) * 100, (t["tpr_ci_high"] - t["tpr"]) * 100],
                        fmt="o", color=color, capsize=3, label=name)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([o.replace(" (", "\n(") for o in order], fontsize=8)
        ax.invert_yaxis()
        ax.set(title=title, xlabel="At-risk students flagged (%, 95% CI)", xlim=(10, 50))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=8, frameon=False)
    fig.suptitle("Test cohort 2014J, top 20% flagged: who among the at-risk students gets flagged?", fontsize=10)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return fig


def fairness_calibration(tables):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, (column, order, title) in zip(axes, GROUPINGS):
        x = np.arange(len(order))
        observed = tables[next(iter(FAIRNESS_MODELS)), column]["base_rate"] * 100
        ax.bar(x, observed, color="lightgray", label="Observed")
        for name, color in FAIRNESS_MODELS.items():
            ax.plot(x, tables[name, column]["mean_predicted"] * 100, "o-", color=color, label=f"Predicted, {name}")
        ax.set_xticks(x)
        ax.set_xticklabels([o.replace(" (", "\n(") for o in order], fontsize=8)
        ax.set(title=title, ylim=(0, 70))
    axes[0].set_ylabel("Failed or withdrew (%)")
    axes[1].legend(fontsize=7, loc="upper right")
    fig.suptitle("Test cohort 2014J: predicted vs observed risk by group", fontsize=10)
    fig.tight_layout()
    return fig


def main():
    _figures.OUT.mkdir(parents=True, exist_ok=True)
    df = build_early_warning_features(load_oulad(ROOT / "data"), cutoff_day=28)
    train, test = prepare_model_data(df, test_presentation="2014J")
    fitted = {name: logistic_regression(train, "at_risk", p) for name, p in MODELS.items()}
    scores = {name: predict_logistic(m, test) for name, m in fitted.items()}

    save(risk_by_clicks(df), "oulad_risk_by_clicks.svg")
    save(roc_curves(test, scores), "oulad_roc_test.svg")
    save(odds_ratio_plot(fitted["B: background + engagement"]), "oulad_odds_ratios.svg")

    tables = _fairness_tables(add_fairness_groups(test), scores)
    save(fairness_tpr(tables), "oulad_fairness_tpr.svg")
    save(fairness_calibration(tables), "oulad_fairness_calibration.svg")


if __name__ == "__main__":
    main()
