"""Load the Open University Learning Analytics Dataset (OULAD) and build early-warning features.

Source: https://archive.ics.uci.edu/dataset/349/open+university+learning+analytics+dataset
Citation: Kuzilek, J., Hlosta, M., & Zdrahal, Z. (2017). Open University Learning Analytics
dataset. Scientific Data, 4, 170171. License: CC BY 4.0. DOI: 10.24432/C5KK69
"""

import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

OULAD_URL = "https://archive.ics.uci.edu/static/public/349/open+university+learning+analytics+dataset.zip"
OULAD_ZIP = "open_university_learning_analytics_dataset.zip"
KEY = ["code_module", "code_presentation", "id_student"]
TABLES = ["courses", "assessments", "vle", "studentInfo", "studentRegistration", "studentAssessment", "studentVle"]

# Ordered levels, from least to most, so they can enter a model as numbers.
EDUCATION_LEVELS = [
    "No Formal quals",
    "Lower Than A Level",
    "A Level or Equivalent",
    "HE Qualification",
    "Post Graduate Qualification",
]
IMD_BANDS = ["0-10%", "10-20%", "20-30%", "30-40%", "40-50%", "50-60%", "60-70%", "70-80%", "80-90%", "90-100%"]

_DTYPES = {
    "studentVle": {"code_module": "category", "code_presentation": "category", "id_student": "int32",
                   "id_site": "int32", "date": "int16", "sum_click": "int32"},
}


def _find_zip(data_dir: Path) -> Path:
    """Return a zip in ``data_dir`` that holds the OULAD tables, downloading it if there is none."""
    for path in sorted(data_dir.glob("*.zip")):
        try:
            with zipfile.ZipFile(path) as zf:
                if any(Path(name).name == "studentInfo.csv" for name in zf.namelist()):
                    return path
        except zipfile.BadZipFile:
            continue
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / OULAD_ZIP
    urllib.request.urlretrieve(OULAD_URL, path)  # about 45 MB
    return path


def load_oulad(data_dir="data", tables=None) -> dict:
    """Load OULAD tables straight from the zip (no unzipping needed).

    Uses the first zip in ``data_dir`` that contains the tables, or downloads it from UCI.
    Missing values, written as "?" in the files, become NaN. Returns a dict of DataFrames
    keyed by table name; pass ``tables`` to load only some (studentVle alone is 10 million rows).
    """
    wanted = TABLES if tables is None else list(tables)
    unknown = set(wanted) - set(TABLES)
    if unknown:
        raise ValueError(f"Unknown OULAD tables: {sorted(unknown)}")

    path = _find_zip(Path(data_dir))
    out = {}
    with zipfile.ZipFile(path) as zf:
        names = {Path(name).stem: name for name in zf.namelist() if name.endswith(".csv")}
        for table in wanted:
            with zf.open(names[table]) as fh:
                out[table] = pd.read_csv(fh, na_values="?", dtype=_DTYPES.get(table))
    return out


def build_early_warning_features(tables: dict, cutoff_day: int = 28) -> pd.DataFrame:
    """One row per student and module presentation, using only what is known before ``cutoff_day``.

    Days count from the module start (day 0), so activity before the start is included.
    Students who unregistered before the cutoff are dropped, because their outcome is already
    known by then; the rest get ``at_risk`` = 1 if they later failed or withdrew.

    Columns: the key, ``code_module``-level fields, ``at_risk``, ``final_result``, and
    - ``clicks``: total VLE clicks before the cutoff, and ``log_clicks`` = log(1 + clicks)
    - ``active_days``: number of days with any VLE activity before the cutoff
    - ``early_assessment_due``: 1 if the module had a non-exam assessment due before the cutoff
    - ``missed_early_assessment``: 1 if such an assessment was due but not submitted by the cutoff
    - ``early_score``: mean score of those submitted by the cutoff (NaN if none)
    - ``imd_level`` (0 = most deprived decile ... 9 = least), ``education_level`` (0-4),
      ``studied_credits``
    """
    info = tables["studentInfo"].copy()
    reg = tables["studentRegistration"]
    df = info.merge(reg[KEY + ["date_unregistration"]], on=KEY, how="left")
    df = df[~(df["date_unregistration"] < cutoff_day)].copy()
    df["at_risk"] = df["final_result"].isin(["Fail", "Withdrawn"]).astype(int)

    vle = tables["studentVle"]
    early = vle[vle["date"] < cutoff_day]
    clicks = early.groupby(KEY, observed=True)["sum_click"].sum().rename("clicks")
    days = early.groupby(KEY, observed=True)["date"].nunique().rename("active_days")
    activity = pd.concat([clicks, days], axis=1).reset_index()
    activity["code_module"] = activity["code_module"].astype(str)
    activity["code_presentation"] = activity["code_presentation"].astype(str)
    df = df.merge(activity, on=KEY, how="left").fillna({"clicks": 0, "active_days": 0})
    df["log_clicks"] = np.log1p(df["clicks"])

    assessments = tables["assessments"]
    due = assessments[(assessments["assessment_type"] != "Exam") & (assessments["date"] < cutoff_day)]
    due_by_module = due.groupby(["code_module", "code_presentation"]).size().rename("n_due").reset_index()
    df = df.merge(due_by_module, on=["code_module", "code_presentation"], how="left").fillna({"n_due": 0})
    df["early_assessment_due"] = (df["n_due"] > 0).astype(int)

    submitted = tables["studentAssessment"].merge(due[["id_assessment", "code_module", "code_presentation"]],
                                                  on="id_assessment")
    submitted = submitted[submitted["date_submitted"] < cutoff_day]
    per_student = submitted.groupby(KEY).agg(n_submitted=("id_assessment", "nunique"), early_score=("score", "mean"))
    df = df.merge(per_student.reset_index(), on=KEY, how="left").fillna({"n_submitted": 0})
    df["missed_early_assessment"] = ((df["n_due"] > 0) & (df["n_submitted"] < df["n_due"])).astype(int)

    df["imd_level"] = df["imd_band"].replace({"10-20": "10-20%"}).map({b: i for i, b in enumerate(IMD_BANDS)})
    df["education_level"] = df["highest_education"].map({e: i for i, e in enumerate(EDUCATION_LEVELS)})
    return df.drop(columns=["n_due", "n_submitted"]).reset_index(drop=True)


MODULE_DUMMIES = [f"module_{m}" for m in ["BBB", "CCC", "DDD", "EEE", "FFF", "GGG"]]  # AAA is the reference
BACKGROUND = ["imd_level_z", "imd_missing", "education_level_z", "studied_credits_z"]
ENGAGEMENT = ["log_clicks_z", "active_days_z", "missed_early_assessment", "early_score_filled_z"]
_CONTINUOUS = ["imd_level", "education_level", "studied_credits", "log_clicks", "active_days", "early_score_filled"]


def prepare_model_data(features: pd.DataFrame, test_presentation: str = "2014J"):
    """Split features into train (earlier presentations) and test (``test_presentation``) and
    add model columns. Everything learned from data comes from the training set only:

    - ``imd_missing`` flag, with missing ``imd_level`` filled by the training median
    - ``early_score_filled``: early score, or the training mean where there is none
      (``missed_early_assessment`` and the module carry that information instead)
    - ``module_*`` dummies (AAA is the reference)
    - ``*_z``: continuous features as z-scores with training means and SDs
    """
    train = features[features["code_presentation"] != test_presentation].copy()
    test = features[features["code_presentation"] == test_presentation].copy()
    if train.empty or test.empty:
        raise ValueError("Both the training and the test set need at least one row.")
    imd_median = train["imd_level"].median()
    score_mean = train["early_score"].mean()

    def add_columns(d):
        d["imd_missing"] = d["imd_level"].isna().astype(int)
        d["imd_level"] = d["imd_level"].fillna(imd_median)
        d["early_score_filled"] = d["early_score"].fillna(score_mean)
        for dummy in MODULE_DUMMIES:
            d[dummy] = (d["code_module"] == dummy.split("_")[1]).astype(int)
        return d

    train, test = add_columns(train), add_columns(test)
    means, sds = train[_CONTINUOUS].mean(), train[_CONTINUOUS].std()
    for d in (train, test):
        for col in _CONTINUOUS:
            d[col + "_z"] = (d[col] - means[col]) / sds[col]
    return train, test


IMD_QUINTILES = ["0-20% (most deprived)", "20-40%", "40-60%", "60-80%", "80-100% (least deprived)"]
EDUCATION_GROUPS = ["Below A Level", "A Level", "HE or higher"]
_EDUCATION_TO_GROUP = {
    "No Formal quals": "Below A Level",
    "Lower Than A Level": "Below A Level",
    "A Level or Equivalent": "A Level",
    "HE Qualification": "HE or higher",
    "Post Graduate Qualification": "HE or higher",
}


def add_fairness_groups(features: pd.DataFrame) -> pd.DataFrame:
    """Add coarser group labels for checking a model across student backgrounds.

    - ``imd_quintile``: area deprivation in fifths (two IMD deciles each), or "missing"
    - ``education_group``: "Below A Level" (incl. no formal qualifications), "A Level",
      "HE or higher" (incl. postgraduate); the smallest categories are merged so each group
      has enough students for stable estimates
    """
    out = features.copy()
    decile = out["imd_band"].replace({"10-20": "10-20%"}).map({b: i for i, b in enumerate(IMD_BANDS)})
    out["imd_quintile"] = (decile // 2).map(dict(enumerate(IMD_QUINTILES))).fillna("missing")
    out["education_group"] = out["highest_education"].map(_EDUCATION_TO_GROUP)
    return out
