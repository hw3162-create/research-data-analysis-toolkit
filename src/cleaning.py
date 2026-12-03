"""Data cleaning helpers for tabular research data."""

import re

import pandas as pd


def missingness_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return the count and percent of missing values for each column.

    Columns are sorted from most to least missing.
    """
    counts = df.isna().sum()
    percents = counts / len(df) * 100 if len(df) else counts * 0.0
    summary = pd.DataFrame({"missing_count": counts, "missing_percent": percents})
    return summary.sort_values("missing_percent", ascending=False)


def drop_duplicate_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with exact duplicate rows removed."""
    return df.drop_duplicates().reset_index(drop=True)


def standardize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with snake_case column names.

    Example: ``"Math Score (%)"`` becomes ``"math_score"``.
    """

    def to_snake(name) -> str:
        name = re.sub(r"[^0-9a-zA-Z]+", "_", str(name).strip())
        return name.strip("_").lower()

    return df.rename(columns={col: to_snake(col) for col in df.columns})
