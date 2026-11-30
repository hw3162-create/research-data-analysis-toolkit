"""Statistical helpers."""
import numpy as np
from scipy import stats

def descriptive_stats(values):
    x=np.asarray(values,dtype=float); x=x[~np.isnan(x)]
    if not x.size:return {"n":0,"mean":np.nan,"sd":np.nan,"median":np.nan,"q1":np.nan,"q3":np.nan}
    return {"n":int(x.size),"mean":float(np.mean(x)),"sd":float(np.std(x,ddof=1)) if x.size>1 else np.nan,"median":float(np.median(x)),"q1":float(np.quantile(x,.25)),"q3":float(np.quantile(x,.75))}

def mean_confidence_interval(values,confidence=.95):
    x=np.asarray(values,dtype=float); x=x[~np.isnan(x)]
    if x.size<2:raise ValueError("At least two non-missing observations are required.")
    mean=np.mean(x); se=stats.sem(x); lo,hi=stats.t.interval(confidence,df=x.size-1,loc=mean,scale=se)
    return float(mean),float(lo),float(hi)

def independent_t_test(group1,group2,equal_var=False):
    a=np.asarray(group1,dtype=float);b=np.asarray(group2,dtype=float);a=a[~np.isnan(a)];b=b[~np.isnan(b)]
    return stats.ttest_ind(a,b,equal_var=equal_var)
