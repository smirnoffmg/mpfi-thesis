"""CES adapter: Kaggle kernel vasportv/springleaf-marketing-response-by-porotov (E70, 01.11.2026).

springleaf-marketing-response: whether a customer responds to a mailing. The notebook's
XGBoost benchmark re-expressed as a scikit-learn Pipeline; the notebook is not executed.
Cell numbers are those of springleaf-marketing-response-by-porotov.ipynb.

  rows     — the author reads the whole train.csv (cell 2) and keeps its first 10000
             rows (cell 4, train[:10000]); the model is fitted on the first 10000 rows of
             our training part, in frame order, as tools/parts.py writes them.
  select   — the float columns, ID and target excluded, in sorted order (cell 4:
             select_dtypes(include=['float']), np.setdiff1d sorts). A dtype belongs to the
             column, not to the rows, so the columns are those of the whole training part,
             as in the author's code, where the dtypes come from reading the whole file
             before the slice; the same columns are taken from the holdout. Gaps stay NaN,
             XGBoost's missing value.
  model    — xgb.train, binary:logistic, max_depth 10, 200 rounds, every other setting the
             library default (cell 5); the score is the predicted probability (cell 5).
             No subsampling is set, so the seed changes nothing.

Not carried over: the unzip cell (1, shell), train.info() (cell 3), the submission file
and the timing (cell 5), the comment with the public score (cell 6). The author's
"silent" parameter is gone from xgboost 1.0+ and only warns; it is not passed.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "vasportv/springleaf-marketing-response-by-porotov"
COMPETITION = "springleaf-marketing-response"
TASK = "binary"
TARGET = "target"
METRIC = "roc_auc"
MSS_COLUMNS = ("VAR_1082", "VAR_1180", "VAR_1081")  # 20.10/4
# The XGBoost settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "num_rounds")
SPLIT_SEED = kaggle.SPLIT_SEED
N_ROWS = 10000

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


class FloatColumns(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: Any = None) -> "FloatColumns":
        floats = X.select_dtypes(include=["float"]).columns
        self.columns_ = list(np.setdiff1d(floats, ["ID", "target"]))
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.columns_]


class XGBTrain(ClassifierMixin, BaseEstimator):
    def __init__(self, max_depth: int = 10, num_rounds: int = 200, random_state: int = 0) -> None:
        self.max_depth = max_depth
        self.num_rounds = num_rounds
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "XGBTrain":
        self.classes_ = np.unique(y)
        params = {"objective": "binary:logistic", "max_depth": self.max_depth,
                  "seed": self.random_state, "nthread": N_JOBS}
        self.booster_ = xgb.train(params, xgb.DMatrix(X, label=y), self.num_rounds)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        positive = self.booster_.predict(xgb.DMatrix(X))
        return np.column_stack([1 - positive, positive])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("select", FloatColumns()), ("model", XGBTrain())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    train = frame.loc[~test].iloc[:N_ROWS]
    pipeline.fit(features.loc[train.index], train[TARGET])
    probabilities = pipeline.predict_proba(features.loc[test])[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
