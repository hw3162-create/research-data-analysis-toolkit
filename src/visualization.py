"""Plot helpers. Each function returns a matplotlib Figure so it can be saved or shown."""

import matplotlib.pyplot as plt
import pandas as pd


def histogram(values, title="Distribution", xlabel="Value", bins=20):
    """Histogram of one numeric variable (missing values are dropped)."""
    fig, ax = plt.subplots()
    ax.hist(pd.Series(values).dropna(), bins=bins, edgecolor="white")
    ax.set(title=title, xlabel=xlabel, ylabel="Frequency")
    fig.tight_layout()
    return fig


def scatterplot(x, y, title="Scatterplot", xlabel="X", ylabel="Y"):
    """Scatterplot of two numeric variables."""
    fig, ax = plt.subplots()
    ax.scatter(x, y, alpha=0.6)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    fig.tight_layout()
    return fig


def boxplot_by_group(df: pd.DataFrame, value_col: str, group_col: str, title=None):
    """Box plot of ``value_col`` for each level of ``group_col``."""
    groups = sorted(df[group_col].dropna().unique())
    data = [df.loc[df[group_col] == g, value_col].dropna() for g in groups]

    fig, ax = plt.subplots()
    ax.boxplot(data)
    ax.set_xticks(range(1, len(groups) + 1))
    ax.set_xticklabels([str(g) for g in groups])
    ax.set(title=title or f"{value_col} by {group_col}", xlabel=group_col, ylabel=value_col)
    fig.tight_layout()
    return fig
