# research-data-analysis-toolkit

A small Python toolkit for **reproducible statistical analysis and visualization of research data**, with worked examples from education and learning analytics: a simulated demo, real secondary-school grades (UCI), and an early-warning model for 27,000 online university students (OULAD), with a check of whether it treats students from different backgrounds fairly.

## Goals

- Provide tested, reusable helpers for the steps most research analyses share: cleaning, descriptive statistics, hypothesis testing, effect sizes and plotting.
- Handle missing values consistently (every statistic drops `NaN` and reports the `n` it used).
- Make analyses reproducible: fixed random seeds, a scripted dataset, and a notebook that runs top to bottom.

## Project structure

```
├── data/
│   ├── generate_sample_data.py            # creates the simulated demo dataset (seed = 42)
│   ├── student_performance_simulated.csv  # created by the script (not committed)
│   ├── studentperformance.zip             # original UCI Student Performance download (CC BY 4.0)
│   ├── open_university_..._dataset.zip    # OULAD, downloaded on first run (not committed: 45 MB)
│   └── student-por.csv, student-mat.csv   # extracted from the zip on first run (not committed)
├── notebooks/
│   ├── 01_student_performance_demo.ipynb  # end-to-end example on simulated data
│   ├── 02_uci_student_performance.ipynb   # same workflow on real UCI data
│   ├── 03_oulad_early_warning.ipynb       # early-warning model on OULAD
│   └── 04_oulad_fairness.ipynb            # fairness check of that model
├── reports/
│   ├── make_figures.py                    # recreates the UCI figures below
│   ├── make_oulad_figures.py              # recreates the OULAD and fairness figures below
│   ├── figures/                           # SVG figures shown in this README
│   └── sample_report.md                   # research report template
├── src/
│   ├── data_loading.py    # loads the UCI data from the included zip (or downloads it)
│   ├── oulad.py           # loads OULAD, builds week-4 early-warning features and fairness groups
│   ├── fairness.py        # model performance by group: AUC, error rates, calibration, bootstrap CIs
│   ├── cleaning.py        # missingness summary, de-duplication, column-name cleanup
│   ├── statistics.py      # descriptives, CIs, t test, Cohen's d, correlation, OLS and logistic regression, AUC
│   └── visualization.py   # histogram, scatterplot, grouped box plot
└── tests/                 # pytest suite for every module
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

## Real-data analysis: UCI Student Performance

[`notebooks/02_uci_student_performance.ipynb`](notebooks/02_uci_student_performance.ipynb) applies the same toolkit to the [UCI Student Performance dataset](https://archive.ics.uci.edu/dataset/320/student+performance) (Cortez & Silva, 2008; CC BY 4.0; DOI [10.24432/C5TG7T](https://doi.org/10.24432/C5TG7T)): real final grades (`G3`, 0 to 20) for 649 students in a Portuguese course, replicated on 395 students in a Math course. The original UCI zip is included in `data/`, so the analysis runs offline:

```python
from src.data_loading import load_uci_student_performance
por = load_uci_student_performance("por")   # or "mat"
```

| Question | Portuguese (n = 649) | Math (n = 395) |
|---|---|---|
| Students planning higher education vs not | +3.5 points, d = 1.14, p < .001 | +3.8 points, d = 0.84, p = .002 |
| Weekly study time vs G3 | r = 0.25 | r = 0.10 |
| Absences vs G3 (excluding G3 = 0) | r = -0.20 | r = -0.21 |

<p>
  <img src="reports/figures/uci_higher_boxplot.svg" width="48%" alt="Final grade by plan to pursue higher education">
  <img src="reports/figures/uci_studytime_boxplot.svg" width="48%" alt="Final grade by weekly study time">
</p>

**Data-quality finding:** every student with a final grade of 0 also has 0 recorded absences (red point below), which suggests these are students who left the course rather than students with perfect attendance. Including them hides the negative link between absences and grades (Math r = 0.03 with them, -0.21 without). The notebook reports both versions.

<img src="reports/figures/uci_absences_scatter.svg" width="70%" alt="Absences vs final grade, with G3 = 0 students highlighted">

*Bubble size shows how many students share a value; 4 Math students with 40 or more absences are not shown.*

### Multiple regression

An OLS model of `G3` on all factors together (students with G3 > 0; earlier grades G1 and G2 deliberately excluded) shows which effects hold up when the others are controlled for:

| Predictor | Portuguese: coef (p) | Math: coef (p) |
|---|---|---|
| Plans higher education | +1.73 (p < .001) | +0.11 (p = .90) |
| Weekly study time (per category) | +0.44 (p < .001) | +0.28 (p = .15) |
| Absences (per absence) | -0.08 (p < .001) | -0.07 (p < .001) |
| Past class failures (per failure) | -1.30 (p < .001) | -1.20 (p < .001) |
| School MS vs GP | -0.97 (p < .001) | -0.76 (p = .13) |
| R² | 0.27 | 0.13 |

<img src="reports/figures/uci_regression_coefficients.svg" width="75%" alt="Standardized regression coefficients for both courses">

Past failures are the strongest and most consistent predictor in both courses, and absences matter in both. The large simple gap for students who plan higher education shrinks in Portuguese and disappears in Math once past failures are controlled for. All results are correlational.

## Early-warning model: Open University Learning Analytics Dataset

[`notebooks/03_oulad_early_warning.ipynb`](notebooks/03_oulad_early_warning.ipynb) asks a classic learning-analytics question: **using only the first four weeks of a module, can we identify students who will fail or withdraw?** It uses [OULAD](https://archive.ics.uci.edu/dataset/349/open+university+learning+analytics+dataset) (Kuzilek, Hlosta & Zdrahal, 2017; CC BY 4.0; DOI [10.24432/C5KK69](https://doi.org/10.24432/C5KK69)): 32,593 enrolments in 7 online modules with demographics, assessments and 10.6 million rows of daily clicks in the virtual learning environment (VLE).

- **Sample:** 27,553 enrolments still registered at day 28 (44% later failed or withdrew). Students who left before day 28, half of all withdrawals, are already gone by the time such a model could run.
- **Features before day 28:** VLE clicks, active days, whether an early assignment was missed and its score, plus area deprivation, prior education, study load and module.
- **Validation:** logistic regression trained on the 2013B, 2013J and 2014B presentations and tested on the newest one, 2014J (9,219 students), as a school would use it.

| Model (tested on 2014J) | AUC | Of the 20% flagged as highest risk, share who failed or withdrew |
|---|---|---|
| A: background only | 0.63 | 57% |
| B: background + early engagement | 0.72 | 67% |
| C: early engagement only | 0.71 | 66% |

(41% of the test cohort failed or withdrew.)

<p>
  <img src="reports/figures/oulad_risk_by_clicks.svg" width="48%" alt="Share who failed or withdrew by quintile of early VLE clicks">
  <img src="reports/figures/oulad_roc_test.svg" width="40%" alt="ROC curves of the three models on the 2014J test cohort">
</p>

<img src="reports/figures/oulad_odds_ratios.svg" width="70%" alt="Odds ratios of model B with 95% confidence intervals">

- **Early engagement carries most of the signal.** With background held constant, missing an assignment due in the first four weeks multiplies the odds of failing or withdrawing by about 6 (odds ratio 6.3), and one SD more clicks, active days or early score lowers the odds by roughly 30-45%. Background adds little once engagement is known (AUC 0.71 to 0.72).
- **A course-design change broke part of the model.** In 2014J, module BBB's first assignment counted for 0% of the grade (5% before). Scores on it fell from about 71 to 59 while fewer BBB students were at risk, so the model over-flagged BBB and overstated risk in the top deciles. Early-warning models need re-checking whenever assessment design changes, and recalibrating on recent cohorts.
- Results are predictive, not causal, and a real system would also need checking for how it treats students from different backgrounds.

### Fairness check: does the model work equally well for every group?

[`notebooks/04_oulad_fairness.ipynb`](notebooks/04_oulad_fairness.ipynb) checks the model on the 2014J test cohort by area deprivation (IMD, in fifths) and prior education. The top 20% of predicted risk are flagged, with the same cut-off for every student. Model C, which uses engagement only, is compared with model B, which also uses background.

| Group comparison (2014J) | AUC | At-risk students flagged, model B | At-risk students flagged, model C |
|---|---|---|---|
| Most deprived fifth vs least deprived fifth | 0.72 vs 0.72 | 39% vs 25% (gap 15 points, 95% CI 10-20) | 34% vs 29% (gap 5, CI 0-10) |
| Below A Level vs HE qualification or higher | 0.71 vs 0.71 | 38% vs 21% (gap 17, CI 13-22) | 33% vs 28% (gap 5, CI 1-10) |

<img src="reports/figures/oulad_fairness_tpr.svg" width="85%" alt="Share of at-risk students flagged by deprivation and prior education, models B and C">

- **The model ranks students equally well in every group** (AUC 0.70-0.73), but one shared cut-off gives unequal results. Model B misses more of the struggling students from advantaged backgrounds and wrongly flags more of the disadvantaged students who pass. The cause is the background variables: at the same level of engagement, a disadvantaged student gets a higher predicted risk.
- **Leaving background out (model C) shrinks these gaps to about 5 points at almost no cost:** AUC 0.72 to 0.71, and both models flag 32% of all at-risk students.
- **The trade-off is in the risk estimates.** Model C gives every group nearly the same predicted risk, so it understates risk in the most deprived areas and overstates it in the least deprived. When base rates differ, equal error rates and accurate group-level probabilities cannot both be had (Kleinberg et al., 2016; Chouldechova, 2017).
- **Group gaps can come from a course.** Women appear wrongly flagged far more often than men (19% vs 5%), but this comes from module BBB, which is 88% women. Without BBB, the false positive rates are similar.

<img src="reports/figures/oulad_fairness_calibration.svg" width="85%" alt="Predicted vs observed risk by deprivation and prior education, models B and C">

The OULAD zip (45 MB) is not stored in the repository: `load_oulad()` uses a copy in `data/` or downloads it from UCI on first use.

## Running the tests

```bash
python -m pytest
```

## API overview

| Module | Function | What it does |
|---|---|---|
| `data_loading` | `load_uci_student_performance(subject, data_dir)` | Load the UCI data (from the included zip, or download it) |
| `cleaning` | `missingness_summary(df)` | Missing count and percent per column |
| | `drop_duplicate_rows(df)` | Remove exact duplicate rows |
| | `standardize_column_names(df)` | Convert column names to `snake_case` |
| `statistics` | `descriptive_stats(values)` | n, mean, SD, median, Q1, Q3 |
| | `mean_confidence_interval(values, confidence=0.95)` | Mean and t-based CI |
| | `independent_t_test(a, b, equal_var=False)` | Welch (default) or Student t test |
| | `cohens_d(a, b)` | Standardized mean difference (pooled SD) |
| | `pearson_correlation(x, y)` | r, p value and n on complete pairs |
| | `ols_regression(df, outcome, predictors, standardize=False)` | OLS coefficients, SE, p values, 95% CIs, R² |
| | `logistic_regression(df, outcome, predictors, standardize=False)` | Logistic regression: coefficients, odds ratios, CIs, McFadden R² |
| | `predict_logistic(model, df)` / `roc_auc(y, scores)` | Predicted probabilities / area under the ROC curve |
| `oulad` | `load_oulad(data_dir, tables=None)` | Load OULAD tables straight from the zip (downloads it if missing) |
| | `build_early_warning_features(tables, cutoff_day=28)` | One row per enrolment with features known before the cutoff |
| | `prepare_model_data(features, test_presentation)` | Train/test split, fill-ins and scaling learned from training data only |
| | `add_fairness_groups(features)` | Add deprivation-fifth and prior-education group labels |
| `fairness` | `group_metrics(y, scores, groups, threshold, n_boot=0)` | Per-group AUC, flag rate, true/false positive rate, precision, calibration gap, bootstrap CIs |
| | `gap_with_ci(y, scores, groups, threshold, group_a, group_b, metric)` | Difference in one metric between two groups, with a bootstrap CI |
| `visualization` | `histogram`, `scatterplot`, `boxplot_by_group` | Return matplotlib figures |

## Roadmap

- Regression diagnostics (residual plots, multicollinearity checks)
- Chi-square test for categorical variables
- Recalibration of predicted risk on recent cohorts
- Repeat the fairness check on later cohorts and on combined groups (for example deprivation by age)
