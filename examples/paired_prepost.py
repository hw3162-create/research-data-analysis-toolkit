"""Run a reproducible analysis of synthetic student pre/post scores."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.cleaning import missingness_summary
from src.statistics import mean_confidence_interval, paired_t_test
from src.visualization import histogram


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", type=Path, help="Save a histogram of score changes.")
    args = parser.parse_args()

    # Each row represents one student. The last student missed the post-test.
    scores = pd.DataFrame(
        {
            "pre": [65, 71, 74, 80, 68, 73],
            "post": [72, 73, 79, 79, 74, None],
        }
    )
    print("Missing scores by assessment")
    print(missingness_summary(scores).to_string())

    complete = scores.dropna(subset=["pre", "post"])
    changes = complete["post"] - complete["pre"]
    mean, lower, upper = mean_confidence_interval(changes)
    result = paired_t_test(complete["post"], complete["pre"])

    print(f"Complete pairs: {len(complete)}/{len(scores)}")
    print(f"Mean change (post − pre): {mean:.2f} points")
    print(f"95% confidence interval: [{lower:.2f}, {upper:.2f}] points")
    print(f"Paired t({len(complete) - 1}): {result.statistic:.3f}, p = {result.pvalue:.4f}")

    if args.plot is not None:
        figure = histogram(
            changes, title="Student score changes", xlabel="Post − pre (points)", bins=5
        )
        try:
            figure.savefig(args.plot, dpi=150)
        finally:
            plt.close(figure)


if __name__ == "__main__":
    main()
