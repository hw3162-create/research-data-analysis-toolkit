"""Visualization helpers."""
import matplotlib.pyplot as plt


def histogram(values, title="Distribution", xlabel="Value", bins=20):
    """Create and return a histogram figure."""
    fig, ax = plt.subplots()
    ax.hist(values, bins=bins)
    ax.set(title=title, xlabel=xlabel, ylabel="Frequency")
    fig.tight_layout()
    return fig


def scatterplot(x, y, title="Scatterplot", xlabel="X", ylabel="Y"):
    """Create and return a scatterplot figure."""
    fig, ax = plt.subplots()
    ax.scatter(x, y)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    fig.tight_layout()
    return fig
