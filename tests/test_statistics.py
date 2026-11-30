import numpy as np
import pytest
from src.statistics import descriptive_stats,mean_confidence_interval

def test_descriptive_stats():
 r=descriptive_stats([1,2,3,4]);assert r["n"]==4;assert r["mean"]==pytest.approx(2.5)
def test_nan_ignored():
 r=descriptive_stats([1,np.nan,3]);assert r["n"]==2;assert r["mean"]==pytest.approx(2)
def test_ci():
 m,l,u=mean_confidence_interval([2,3,4,5,6]);assert l<m<u
def test_ci_minimum():
 with pytest.raises(ValueError):mean_confidence_interval([5])
