import io
import zipfile

import numpy as np
import pandas as pd
import pytest

from src.oulad import build_early_warning_features, load_oulad, prepare_model_data

M, P = "AAA", "2014J"


def _tables():
    """Four students in one module: s1 engaged, s2 inactive and missed the assignment,
    s3 withdrew before the cutoff (must be dropped), s4 withdrew later (at risk)."""
    info = pd.DataFrame({
        "code_module": M, "code_presentation": P, "id_student": [1, 2, 3, 4],
        "imd_band": ["0-10%", "10-20", None, "90-100%"],
        "highest_education": ["No Formal quals", "A Level or Equivalent", "HE Qualification",
                              "Post Graduate Qualification"],
        "studied_credits": [60, 120, 60, 30],
        "final_result": ["Pass", "Fail", "Withdrawn", "Withdrawn"],
    })
    registration = pd.DataFrame({
        "code_module": M, "code_presentation": P, "id_student": [1, 2, 3, 4],
        "date_registration": [-20, -10, -5, -30], "date_unregistration": [np.nan, np.nan, 10, 90],
    })
    vle = pd.DataFrame({
        "code_module": M, "code_presentation": P,
        "id_student": [1, 1, 1, 1, 2, 4],
        "id_site": 100, "date": [-3, 5, 5, 40, 30, 2], "sum_click": [10, 3, 2, 99, 7, 4],
    })
    assessments = pd.DataFrame({
        "code_module": M, "code_presentation": P, "id_assessment": [11, 12, 13],
        "assessment_type": ["TMA", "TMA", "Exam"], "date": [20, 60, np.nan], "weight": [10, 20, 100],
    })
    student_assessment = pd.DataFrame({
        "id_assessment": [11, 11, 12], "id_student": [1, 4, 1],
        "date_submitted": [19, 25, 58], "is_banked": 0, "score": [80, 40, 90],
    })
    return {"studentInfo": info, "studentRegistration": registration, "studentVle": vle,
            "assessments": assessments, "studentAssessment": student_assessment}


def test_features_use_only_data_before_the_cutoff():
    f = build_early_warning_features(_tables(), cutoff_day=28).set_index("id_student")
    assert 3 not in f.index                       # unregistered before day 28
    assert f.loc[1, "clicks"] == 15               # day 40 is after the cutoff
    assert f.loc[1, "active_days"] == 2           # days -3 and 5
    assert f.loc[2, "clicks"] == 0                # only clicked on day 30
    assert f.loc[1, "log_clicks"] == pytest.approx(np.log1p(15))


def test_outcome_and_early_assessment_fields():
    f = build_early_warning_features(_tables(), cutoff_day=28).set_index("id_student")
    assert f["at_risk"].to_dict() == {1: 0, 2: 1, 4: 1}
    assert f["early_assessment_due"].eq(1).all()
    assert f.loc[1, "missed_early_assessment"] == 0 and f.loc[1, "early_score"] == 80  # day-58 score ignored
    assert f.loc[2, "missed_early_assessment"] == 1 and np.isnan(f.loc[2, "early_score"])
    assert f.loc[4, "early_score"] == 40


def test_background_levels_are_ordered_numbers():
    f = build_early_warning_features(_tables(), cutoff_day=28).set_index("id_student")
    assert f.loc[1, "imd_level"] == 0 and f.loc[2, "imd_level"] == 1 and f.loc[4, "imd_level"] == 9
    assert f.loc[1, "education_level"] == 0 and f.loc[4, "education_level"] == 4


def test_load_oulad_reads_tables_from_a_local_zip(tmp_path, monkeypatch):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, table in _tables().items():
            zf.writestr(f"{name}.csv", table.fillna("?").to_csv(index=False))
    (tmp_path / "oulad.zip").write_bytes(buf.getvalue())

    def no_network(*args, **kwargs):
        raise AssertionError("should not download when a local zip exists")

    monkeypatch.setattr("urllib.request.urlretrieve", no_network)
    tables = load_oulad(tmp_path, tables=["studentInfo", "studentRegistration"])
    assert set(tables) == {"studentInfo", "studentRegistration"}
    assert tables["studentInfo"]["imd_band"].isna().sum() == 1      # "?" read as missing
    assert tables["studentRegistration"]["date_unregistration"].isna().sum() == 2


def test_load_oulad_rejects_unknown_table(tmp_path):
    with pytest.raises(ValueError):
        load_oulad(tmp_path, tables=["grades"])


def test_prepare_model_data_learns_only_from_training_rows():
    features = pd.DataFrame({
        "code_module": ["AAA", "BBB", "BBB", "CCC"],
        "code_presentation": ["2013J", "2013J", "2013J", "2014J"],
        "imd_level": [2.0, 4.0, np.nan, np.nan],
        "early_score": [60.0, np.nan, 80.0, 10.0],
        "education_level": [1, 2, 3, 0],
        "studied_credits": [60, 60, 120, 30],
        "log_clicks": [1.0, 2.0, 3.0, 9.0],
        "active_days": [1, 2, 3, 20],
    })
    train, test = prepare_model_data(features, test_presentation="2014J")
    assert len(train) == 3 and len(test) == 1
    assert test["imd_level"].iloc[0] == 3.0           # training median of 2 and 4
    assert test["imd_missing"].iloc[0] == 1
    assert train["early_score_filled"].iloc[1] == 70.0  # training mean of 60 and 80
    assert test["module_CCC"].iloc[0] == 1 and test["module_BBB"].iloc[0] == 0
    assert train["log_clicks_z"].mean() == pytest.approx(0)
    assert test["log_clicks_z"].iloc[0] == pytest.approx((9 - 2) / 1)   # scaled with training mean and SD


def test_add_fairness_groups():
    from src.oulad import add_fairness_groups

    df = pd.DataFrame({
        "imd_band": ["0-10%", "10-20", "90-100%", "40-50%", None],
        "highest_education": ["No Formal quals", "Lower Than A Level", "Post Graduate Qualification",
                              "A Level or Equivalent", "HE Qualification"],
    })
    out = add_fairness_groups(df)
    assert list(out["imd_quintile"]) == ["0-20% (most deprived)", "0-20% (most deprived)",
                                         "80-100% (least deprived)", "40-60%", "missing"]
    assert list(out["education_group"]) == ["Below A Level", "Below A Level", "HE or higher", "A Level",
                                            "HE or higher"]
    assert "imd_quintile" not in df.columns
