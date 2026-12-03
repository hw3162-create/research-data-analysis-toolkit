# Data

## student_performance_simulated.csv

Simulated data for the demo notebook, created by running `python data/generate_sample_data.py` (seed 42). The CSV is not committed; the script recreates it identically. **These are not real students.**

- **Unit of analysis:** one row per student (300 students, plus 5 deliberate duplicate rows)
- **Variables:** `Student ID`, `Gender`, `Test Prep` (completed / none), `Study Hours` (per week, ~3% missing on purpose), `Attendance (%)`, `Math Score`, `Reading Score` (0 to 100)
- **How scores were generated:** a linear function of study hours, attendance and test prep, plus random noise

## student-por.csv and student-mat.csv (real data)

UCI Student Performance dataset: grades and survey data for students in two Portuguese secondary schools (Portuguese course: 649 students; Math course: 395).

- Source: https://archive.ics.uci.edu/dataset/320/student+performance
- Citation: Cortez, P. (2008). Student Performance [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5TG7T
- License: CC BY 4.0
- Downloaded automatically by `src/data_loading.py` and not committed to this repository. Files use `;` as the separator.

## Using your own data

Use public, de-identified data only. Document the source, license, unit of analysis, variables and limitations here. Do not commit sensitive or identifiable data.
