# LucasBench v2 Open Submissions

Submit any CPU-only macroeconomic OOD estimator via pull request by adding `submissions/<model_name>.py` implementing:

```python
class Estimator:
    def fit(self, X, y, env):
        ...
        return self

    def predict(self, X):
        ...
```

Score your submission locally against all 42 synthetic worlds:

```bash
constance score-submission --path submissions/example_ridge.py
```

CI (`.github/workflows/pr_validate.yml`) automatically smoke-tests every submission PR and reports `mean_ood_rmse`, `median_ood_r2`, and `clipped_skill`.
