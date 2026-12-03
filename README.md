# research-data-analysis-toolkit

A small Python toolkit for **reproducible statistical analysis and visualization of research data**, with a worked example from education / learning analytics.

## Goals

- Provide tested, reusable helpers for the steps most research analyses share: cleaning, descriptive statistics, hypothesis testing, effect sizes and plotting.
- Handle missing values consistently (every statistic drops `NaN` and reports the `n` it used).
- Make analyses reproducible: fixed random seeds, a scripted dataset, and a notebook that runs top to bottom.

## Project structure

```
├── data/
│   ├── generate_sample_data.py            # creates the simulated demo dataset (seed = 42)
│   └── student_performance_simulated.csv  # created by the script (not committed)
├── notebooks/
│   └── 01_student_performance_demo.ipynb  # end-to-end example analysis
├── reports/
│   └── sample_report.md                   # research report template
├── src/
│   ├── cleaning.py        # missingness summary, de-duplication, column-name cleanup
│   ├── statistics.py      # descriptives, CIs, Welch t test, Cohen's d, Pearson r
│   └── visualization.py   # histogram, scatterplot, grouped box plot
└── tests/                 # pytest suite for all three modules
```

## Installation

```bash
git clone https://github.com/hw3162-create/research-data-analysis-toolkit.git
cd research-data-analysis-toolkit
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Quick start

Create the demo dataset first (the notebook also does this automatically if the file is missing):

```bash
python data/generate_sample_data.py
```

```python
import pandas as pd
from src.cleaning import standardize_column_names, drop_duplicate_rows, missingness_summary
from src.statistics import descriptive_stats, independent_t_test, cohens_d

df = pd.read_csv("data/student_performance_simulated.csv")
df = drop_duplicate_rows(standardize_column_names(df))

print(missingness_summary(df))
print(descriptive_stats(df["math_score"]))

prep = df.loc[df["test_prep"] == "completed", "math_score"]
no_prep = df.loc[df["test_prep"] == "none", "math_score"]
print(independent_t_test(prep, no_prep))   # Welch's t test
print(cohens_d(prep, no_prep))             # effect size
```

## Demo analysis

[`notebooks/01_student_performance_demo.ipynb`](notebooks/01_student_performance_demo.ipynb) asks two questions about 300 (simulated) students:

| Question | Method | Result |
|---|---|---|
| Do students who completed test prep score higher in math? | Welch t test + Cohen's d | 77.2 vs 71.2, t = 5.15, p < .001, d = 0.63 |
| How is weekly study time related to math score? | Pearson correlation | r = 0.48, p < .001, n = 291 |

The dataset is **simulated** with a fixed seed so that the whole workflow is reproducible; the numbers illustrate the method, not real-world findings. Run the notebook to see the plots.

## Running the tests

```bash
python -m pytest
```

## API overview

| Module | Function | What it does |
|---|---|---|
| `cleaning` | `missingness_summary(df)` | Missing count and percent per column |
| | `drop_duplicate_rows(df)` | Remove exact duplicate rows |
| | `standardize_column_names(df)` | Convert column names to `snake_case` |
| `statistics` | `descriptive_stats(values)` | n, mean, SD, median, Q1, Q3 |
| | `mean_confidence_interval(values, confidence=0.95)` | Mean and t-based CI |
| | `independent_t_test(a, b, equal_var=False)` | Welch (default) or Student t test |
| | `cohens_d(a, b)` | Standardized mean difference (pooled SD) |
| | `pearson_correlation(x, y)` | r, p value and n on complete pairs |
| `visualization` | `histogram`, `scatterplot`, `boxplot_by_group` | Return matplotlib figures |

## Roadmap

- Regression helpers (OLS with controls) and assumption checks
- Chi-square test for categorical variables
- Apply the toolkit to a public education dataset
