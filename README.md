# research-data-analysis-toolkit
Python toolkit for reproducible statistical analysis and research data visualization.

## Paired pre/post scores

Use paired observations when the same students complete a pre-test and a
post-test. Arrange both lists in the same student order. The test drops a
student's entire pair if either score is missing (`float("nan")`).

```python
from src.statistics import paired_t_test

pre = [65, 71, 74, 80, 68]
post = [72, 73, 79, 79, 74]
result = paired_t_test(pre, post)
print(result.statistic, result.pvalue)
```

The statistic uses post minus pre (second argument minus first), so a
positive value corresponds to higher scores on average after the
intervention. The two-sided test assumes independent pairs and, for small
samples, approximately normally distributed differences. If every student's
change is identical, the t statistic is undefined and the function raises a
`ValueError`.

### Run the complete example

From the repository root, install the dependencies and run the example
with synthetic scores. The output shows missingness, the number of
complete pairs, the mean change, its 95% confidence interval, and the
paired t-test. The example uses **post minus pre** for both the mean
change and the test statistic, so a positive value indicates an increase.

```bash
python -m pip install -r requirements.txt
python -m examples.paired_prepost
python -m examples.paired_prepost --plot score_changes.png
```
