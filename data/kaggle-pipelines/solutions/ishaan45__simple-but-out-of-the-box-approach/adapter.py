"""CES adapter: Kaggle kernel ishaan45/simple-but-out-of-the-box-approach (E70).

santander-value-prediction-challenge: the value of a customer's transactions. The
notebook's Lasso re-expressed as a scikit-learn Pipeline; the notebook is not executed.
Cell numbers are those of simple-but-out-of-the-box-approach.ipynb.

  target   — log1p of `target` for the fit, expm1 of the prediction (cells 22, 38).
  features — every column but ID and target (cell 22).
  select   — SelectKBest(mutual_info_regression, k=200) fitted on the training part
             (cells 32–33). mutual_info_regression is unseeded in the notebook; its
             random_state (the jitter it adds before the nearest-neighbour estimate)
             gets the run's model seed (01.11 a).
  scale    — MaxAbsScaler (cells 2, 35): fitted on the training rows for the fit, and
             fitted again on the rows being predicted (`te_data = scaler.fit_transform
             (X_te)`), so the holdout is scaled by its own maximum absolute values; kept.
  model    — Lasso(alpha=1e-7, max_iter=10000) (cells 35–37).

Not carried over: the EDA and plots (cells 4–21), the IsolationForest cells, which are
commented out (25–29), and the submission file (cell 38; its clip is commented out too).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
RMSLE on `target` with negative predictions clipped to 0 for the score only, as
compare.py scores it; predictions are the author's expm1 values, unclipped.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import SelectKBest, mutual_info_regression
from sklearn.linear_model import Lasso
from sklearn.metrics import mean_squared_log_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MaxAbsScaler

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "ishaan45/simple-but-out-of-the-box-approach"
COMPETITION = "santander-value-prediction-challenge"
TASK = "regression"
TARGET = "target"
METRIC = "rmsle"
MSS_COLUMNS = ("f190486d6", "024c577b9", "5c6487af1")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED
DROP = ["ID", TARGET]


class MutualInfoSelect(BaseEstimator, TransformerMixin):
    """Cells 32–33: the k columns of highest mutual information with the target."""

    def __init__(self, k: int = 200, random_state: int = 0) -> None:
        self.k = k
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> "MutualInfoSelect":
        def score(X_: Any, y_: Any) -> Any:
            return mutual_info_regression(X_, y_, random_state=self.random_state)

        self.select_ = SelectKBest(score, k=self.k).fit(X, y)
        return self

    def transform(self, X: Any) -> Any:
        return self.select_.transform(X)


class OwnMaxAbs(BaseEstimator, TransformerMixin):
    """Cell 35: MaxAbsScaler fitted on whatever rows it scales, the predicted ones included."""

    def fit(self, X: Any, y: Any = None) -> "OwnMaxAbs":
        return self

    def transform(self, X: Any) -> Any:
        return MaxAbsScaler().fit_transform(X)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("select", MutualInfoSelect(k=200)),
        ("scale", OwnMaxAbs()),
        ("model", Lasso(alpha=0.0000001, max_iter=10000)),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=DROP)
    pipeline.fit(features.loc[~test], np.log1p(frame.loc[~test, TARGET]))
    predicted = np.expm1(pipeline.predict(features.loc[test]))
    metric = np.sqrt(mean_squared_log_error(frame.loc[test, TARGET], np.clip(predicted, 0, None)))
    return RunResult(float(metric), frame.index[test].to_numpy(), predicted)
