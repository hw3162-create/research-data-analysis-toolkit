"""Generate a simulated student-performance dataset for the demo notebook.

The data are SIMULATED (not real students). A fixed random seed makes the
output identical on every run, so the demo is fully reproducible.

Usage (from the repository root):
    python data/generate_sample_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_STUDENTS = 300
OUTPUT = Path(__file__).parent / "student_performance_simulated.csv"


def generate(n: int = N_STUDENTS, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    gender = rng.choice(["female", "male"], size=n)
    test_prep = rng.choice(["completed", "none"], size=n, p=[0.35, 0.65])
    study_hours = np.clip(rng.normal(8, 3, size=n), 0, 20).round(1)
    attendance = np.clip(rng.normal(88, 8, size=n), 50, 100).round(0)

    # Scores depend on study time, attendance and test preparation, plus noise.
    base = 40 + 1.8 * study_hours + 0.2 * attendance + 6 * (test_prep == "completed")
    math_score = np.clip(base + rng.normal(0, 8, size=n), 0, 100).round(0)
    reading_score = np.clip(base + 3 + rng.normal(0, 8, size=n), 0, 100).round(0)

    df = pd.DataFrame(
        {
            "Student ID": np.arange(1, n + 1),
            "Gender": gender,
            "Test Prep": test_prep,
            "Study Hours": study_hours,
            "Attendance (%)": attendance,
            "Math Score": math_score,
            "Reading Score": reading_score,
        }
    )

    # Add some realistic messiness: ~3% missing study hours and 5 duplicate rows.
    missing_idx = rng.choice(n, size=int(n * 0.03), replace=False)
    df.loc[missing_idx, "Study Hours"] = np.nan
    df = pd.concat([df, df.sample(5, random_state=seed)], ignore_index=True)
    return df


if __name__ == "__main__":
    data = generate()
    data.to_csv(OUTPUT, index=False)
    print(f"Wrote {len(data)} rows to {OUTPUT}")
