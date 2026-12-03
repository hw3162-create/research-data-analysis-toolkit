"""Create the SVG figures shown in the README from the UCI Student Performance data.

Usage (from the repository root):
    python reports/make_figures.py
"""

import io
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data_loading import load_uci_student_performance  # noqa: E402
from src.statistics import ols_regression  # noqa: E402
from src.visualization import boxplot_by_group  # noqa: E402

OUT = ROOT / "reports" / "figures"
plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "toolkit", "font.size": 10, "figure.figsize": (6, 4)})

PREDICTORS = ["higher_yes", "studytime", "absences", "failures", "school_MS"]
LABELS = {
    "higher_yes": "Plans higher education",
    "studytime": "Weekly study time (category)",
    "absences": "Absences",
    "failures": "Past class failures",
    "school_MS": "School: MS vs GP",
}


def _hoist_marker_style(match):
    """Move a style shared by every marker in a group onto the group (markers inherit it)."""
    uses = match.group(2)
    styles = set(re.findall(r' style="([^"]*)"', uses))
    if len(styles) != 1 or uses.count("<use") < 20:
        return match.group(0)
    style = styles.pop()
    return f'<g clip-path="{match.group(1)}" style="{style}">' + uses.replace(f' style="{style}"', "") + "</g>"


def save(fig, name):
    """Save as SVG, minified (fewer decimals, no boilerplate) to keep the files small."""
    buf = io.StringIO()
    fig.savefig(buf, format="svg", metadata={"Date": None})
    plt.close(fig)
    svg = buf.getvalue()
    svg = re.sub(r"(\d+\.\d{2})\d+", r"\1", svg)  # fewer decimals
    svg = re.sub(r"<!DOCTYPE[^>]*>|<metadata>.*?</metadata>", "", svg, flags=re.S)  # drop boilerplate
    svg = re.sub(r"font-family: [^;\"]*", "font-family: sans-serif", svg)  # short font list
    svg = re.sub(r">\s+<", "><", svg)  # whitespace between tags
    svg = re.sub(r"\s*\n\s*", " ", svg)  # newlines inside path data
    svg = re.sub(r'<g clip-path="([^"]*)">((?:<use [^>]*/>)+)</g>', _hoist_marker_style, svg)
    (OUT / name).write_text(svg)
    print("wrote", OUT / name)


def absences_scatter(df):
    """Bubble plot of absences vs G3; bubble size = number of students, zeros highlighted."""
    counts = df.groupby(["absences", "G3"]).size().reset_index(name="n")
    counts = counts[counts["absences"] < 40]  # a few extreme values are left out for readability
    counts["n"] = counts["n"].clip(upper=8)  # cap bubble size so the plot stays readable
    zero = counts["G3"] == 0
    fig, ax = plt.subplots()
    # One marker style per bubble size keeps the SVG small (markers are reused, not redrawn).
    for i, (n, group) in enumerate(counts[~zero].groupby("n")):
        ax.plot(group["absences"], group["G3"], "o", markersize=3 + 1.5 * n, alpha=0.5, color="tab:blue",
                linestyle="none", label="Students with a final grade (size = count)" if i == 0 else None)
    ax.plot(counts.loc[zero, "absences"], counts.loc[zero, "G3"], "o", markersize=9, color="tab:red",
            linestyle="none", label="G3 = 0 (all have 0 recorded absences)")
    ax.set(title="Absences vs. final grade (Math course)", xlabel="Number of school absences",
           ylabel="Final grade G3 (0-20)")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    return fig


def coefficient_plot(datasets):
    """Standardized regression coefficients with 95% CIs for each course."""
    fig, ax = plt.subplots(figsize=(6.5, 4))
    offsets = {"Portuguese": -0.15, "Math": 0.15}
    for label, df in datasets.items():
        data = df[df["G3"] > 0].assign(
            higher_yes=lambda d: (d["higher"] == "yes").astype(int),
            school_MS=lambda d: (d["school"] == "MS").astype(int),
        )
        table = ols_regression(data, "G3", PREDICTORS, standardize=True)["table"].loc[PREDICTORS]
        y = [i + offsets[label] for i in range(len(PREDICTORS))]
        ax.errorbar(table["coef"], y, xerr=table["coef"] - table["ci_low"], fmt="o", capsize=3, label=label)
    ax.axvline(0, color="grey", linewidth=0.8)
    ax.set_yticks(range(len(PREDICTORS)))
    ax.set_yticklabels([LABELS[p] for p in PREDICTORS])
    ax.invert_yaxis()
    ax.set(title="What predicts the final grade?\n(standardized OLS regression, students with G3 > 0)",
           xlabel="Standardized coefficient (beta) with 95% CI")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    por = load_uci_student_performance("por", data_dir=ROOT / "data")
    mat = load_uci_student_performance("mat", data_dir=ROOT / "data")

    save(boxplot_by_group(por, "G3", "higher", title="Final grade by plan to pursue higher education (Portuguese)"),
         "uci_higher_boxplot.svg")
    save(boxplot_by_group(por, "G3", "studytime", title="Final grade by weekly study time (Portuguese)"),
         "uci_studytime_boxplot.svg")
    save(absences_scatter(mat), "uci_absences_scatter.svg")
    save(coefficient_plot({"Portuguese": por, "Math": mat}), "uci_regression_coefficients.svg")


if __name__ == "__main__":
    main()
