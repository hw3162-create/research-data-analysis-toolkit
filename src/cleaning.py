"""Small utilities for basic data cleaning."""
import pandas as pd


def missingness_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return counts and percentages of missing values per column."""
    counts = df.isna().sum()
    return pd.DataFrame({
        "missing_count": counts,
        "missing_percent": counts / len(df) * 100 if len(df) else 0,
    }).sort_values("missing_percent", ascending=False)


def drop_duplicate_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with duplicate rows removed."""
    return df.drop_duplicates().copy()
