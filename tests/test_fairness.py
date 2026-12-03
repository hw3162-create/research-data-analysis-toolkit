import numpy as np
import pandas as pd
import pytest

from src.fairness import gap_with_ci, group_metrics


@pytest.fixture
def toy():
    # Group a: 4 students, group b: 4 students; threshold 0.5.
    y = [1, 1, 0, 0, 1, 0, 0, 0]
    scores = [0.9, 0.4, 0.6, 0.1, 0.8, 0.7, 0.2, 0.3]
    groups = ["a", "a", "a", "a", "b", "b", "b", "b"]
    return y, scores, groups


def test_group_metrics_hand_computed(toy):
    y, scores, groups = toy
    out = group_metrics(y, scores, groups, threshold=0.5)
    assert list(out.index) == ["all", "a", "b"]

    a = out.loc["a"]
    assert a["n"] == 4
    assert a["base_rate"] == pytest.approx(0.5)
    assert a["mean_predicted"] == pytest.approx(0.5)
    assert a["calibration_gap"] == pytest.approx(0.0)
    assert a["flag_rate"] == pytest.approx(0.5)      # 0.9 and 0.6 are flagged
    assert a["tpr"] == pytest.approx(0.5)            # 1 of 2 at-risk students flagged
    assert a["fpr"] == pytest.approx(0.5)            # 1 of 2 others flagged
    assert a["precision"] == pytest.approx(0.5)
    assert a["auc"] == pytest.approx(0.75)           # pairs: (0.9>0.6, 0.9>0.1, 0.4<0.6, 0.4>0.1)

    b = out.loc["b"]
    assert b["tpr"] == pytest.approx(1.0)
    assert b["fpr"] == pytest.approx(1 / 3)
    assert b["precision"] == pytest.approx(0.5)
    assert b["auc"] == pytest.approx(1.0)

    assert out.loc["all", "n"] == 8
    assert out.loc["all", "tpr"] == pytest.approx(2 / 3)


def test_missing_group_labels_form_their_own_group():
    out = group_metrics([1, 0, 1, 0], [0.8, 0.2, 0.7, 0.3], ["x", "x", None, np.nan], threshold=0.5)
    assert "missing" in out.index
    assert out.loc["missing", "n"] == 2


def test_single_class_group_gives_nan_auc():
    out = group_metrics([1, 1, 0, 1], [0.9, 0.8, 0.1, 0.3], ["a", "a", "b", "b"], threshold=0.5)
    assert np.isnan(out.loc["a", "auc"])
    assert np.isnan(out.loc["a", "fpr"])
    assert out.loc["a", "tpr"] == 1.0


def test_no_flagged_students_gives_nan_precision():
    out = group_metrics([1, 0], [0.2, 0.1], ["a", "a"], threshold=0.5)
    assert np.isnan(out.loc["a", "precision"])
    assert out.loc["a", "flag_rate"] == 0


def test_bootstrap_ci_contains_estimate():
    rng = np.random.default_rng(1)
    n = 400
    y = rng.integers(0, 2, n)
    scores = np.clip(0.3 * y + rng.uniform(0, 0.7, n), 0, 1)
    groups = rng.choice(["a", "b"], n)
    out = group_metrics(y, scores, groups, threshold=0.5, n_boot=200, seed=3)
    for g in ["all", "a", "b"]:
        for m in ["auc", "tpr", "fpr"]:
            assert out.loc[g, f"{m}_ci_low"] <= out.loc[g, m] <= out.loc[g, f"{m}_ci_high"]
    # Same seed, same result.
    again = group_metrics(y, scores, groups, threshold=0.5, n_boot=200, seed=3)
    pd.testing.assert_frame_equal(out, again)


def test_group_metrics_validates_input():
    with pytest.raises(ValueError):
        group_metrics([1, 0], [0.5], ["a", "a"], threshold=0.5)
    with pytest.raises(ValueError):
        group_metrics([1, 2], [0.5, 0.5], ["a", "a"], threshold=0.5)
    with pytest.raises(ValueError):
        group_metrics([1, 0], [0.5, np.nan], ["a", "a"], threshold=0.5)


def test_gap_with_ci(toy):
    y, scores, groups = toy
    gap = gap_with_ci(y, scores, groups, threshold=0.5, group_a="b", group_b="a", metric="tpr", n_boot=200)
    assert gap["difference"] == pytest.approx(0.5)
    assert gap["ci_low"] <= gap["difference"] <= gap["ci_high"]
    with pytest.raises(ValueError):
        gap_with_ci(y, scores, groups, 0.5, "a", "z")
    with pytest.raises(ValueError):
        gap_with_ci(y, scores, groups, 0.5, "a", "b", metric="accuracy")
