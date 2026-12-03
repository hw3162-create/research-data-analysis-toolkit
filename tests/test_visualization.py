import matplotlib

matplotlib.use("Agg")  # no display needed for tests

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.visualization import boxplot_by_group, histogram, scatterplot


def test_histogram_handles_missing_values():
    fig = histogram([1, 2, np.nan, 3], title="T")
    assert fig.axes[0].get_title() == "T"
    plt.close(fig)


def test_scatterplot_labels():
    fig = scatterplot([1, 2, 3], [3, 2, 1], xlabel="hours", ylabel="score")
    ax = fig.axes[0]
    assert ax.get_xlabel() == "hours"
    assert ax.get_ylabel() == "score"
    plt.close(fig)


def test_boxplot_by_group_one_box_per_group():
    df = pd.DataFrame({"score": [1, 2, 3, 4, 5, 6], "group": ["a", "a", "b", "b", "c", "c"]})
    fig = boxplot_by_group(df, "score", "group")
    labels = [t.get_text() for t in fig.axes[0].get_xticklabels()]
    assert labels == ["a", "b", "c"]
    plt.close(fig)
