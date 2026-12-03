import numpy as np
import pandas as pd

from src.cleaning import drop_duplicate_rows, missingness_summary, standardize_column_names


def test_missingness_summary():
    df = pd.DataFrame({"a": [1, np.nan, 3, np.nan], "b": [1, 2, 3, 4]})
    summary = missingness_summary(df)
    assert summary.index[0] == "a"
    assert summary.loc["a", "missing_count"] == 2
    assert summary.loc["a", "missing_percent"] == 50
    assert summary.loc["b", "missing_count"] == 0


def test_missingness_summary_empty_frame():
    summary = missingness_summary(pd.DataFrame({"a": []}))
    assert summary.loc["a", "missing_percent"] == 0


def test_drop_duplicate_rows():
    df = pd.DataFrame({"a": [1, 1, 2], "b": ["x", "x", "y"]})
    result = drop_duplicate_rows(df)
    assert len(result) == 2
    assert list(result.index) == [0, 1]
    assert len(df) == 3  # original unchanged


def test_standardize_column_names():
    df = pd.DataFrame(columns=["Math Score (%)", "  Study Hours ", "gender"])
    assert list(standardize_column_names(df).columns) == ["math_score", "study_hours", "gender"]
