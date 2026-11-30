"""Basic cleaning helpers."""
import pandas as pd

def missingness_summary(df: pd.DataFrame) -> pd.DataFrame:
    counts=df.isna().sum()
    return pd.DataFrame({"missing_count":counts,"missing_percent":counts/len(df)*100 if len(df) else 0}).sort_values("missing_percent",ascending=False)

def drop_duplicate_rows(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop_duplicates().copy()
