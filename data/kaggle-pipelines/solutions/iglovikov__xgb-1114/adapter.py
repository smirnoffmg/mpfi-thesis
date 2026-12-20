"""CES adapter: Kaggle kernel iglovikov/xgb-1114 (E70, 01.11.2026).

allstate-claims-severity: the loss of an insurance claim. The kernel's script
re-expressed as a scikit-learn Pipeline; the script itself is not executed. Line
numbers are those of xgb-1114.py.

  encode — over the training and test rows together (l. 9–12, 20–34): for every string
           column of the training rows whose number of distinct values differs between
           the training and the test rows, the values found in only one of the two parts
           become missing (l. 21–32); then every string column is coded by
           pd.factorize(sort=True), missing as -1 (l. 34). Fitted on every row at once,
           training part first (`first_part` rows); id dropped (l. 42–43). No label
           reaches the coding: it sees features only, as the author does with train and test.
  model  — xgboost (eta 0.01, max_depth 12, min_child_weight 1, subsample 0.8,
           colsample_bytree 0.5, alpha 1, gamma 1, seed 2016 by the author; default
           squared error) for int(2012 / 0.9) = 2235 rounds on log(loss + 200), predicting
           exp(·) − 200 (l. 39–64).

Not carried over: the author's feval (l. 15–17, 62) — xgb.train is given no evaluation
set, so the metric is never computed; the submission file (l. 66–70). 'silent' and
'verbose_eval' in the params are not xgboost parameters today and were ignored then too
(verbose_eval is an argument of xgb.train); they are left out.

The author's seed 2016 is replaced by the run's model seed. Today's pandas and xgboost
(20.10/7): strings are read as str columns, which select_dtypes(include=object) still
selects; the default tree method is hist.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
MAE (the competition's), predictions are losses.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "iglovikov/xgb-1114"
COMPETITION = "allstate-claims-severity"
TASK = "regression"
TARGET = "loss"
METRIC = "mae"
MSS_COLUMNS = ("cat80", "cat79", "cat100")  # 20.10/4
# The XGBoost settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "min_child_weight")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
SHIFT = 200
ROUNDS = int(2012 / 0.9)


class AuthorEncode(BaseEstimator, TransformerMixin):
    """Lines 20–34 over every row; the first `first_part` rows are the author's train."""

    def __init__(self, first_part: int = 0) -> None:
        self.first_part = first_part

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorEncode":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        joined = X.reset_index(drop=True).copy()
        cut = self.first_part or len(joined)
        train, test = joined.iloc[:cut], joined.iloc[cut:]
        for column in list(train.select_dtypes(include=["object", "str"]).columns):
            if train[column].nunique() != test[column].nunique():
                set_train = set(train[column].unique())
                set_test = set(test[column].unique())
                remove = (set_train - set_test).union(set_test - set_train)
                joined[column] = joined[column].where(~joined[column].isin(remove), np.nan)
            joined[column] = pd.factorize(joined[column].values, sort=True)[0]
        return joined.drop(columns=["id"])


class LogShiftXGB(RegressorMixin, BaseEstimator):
    """Lines 39–64: xgb.train on log(loss + 200), predictions exp(·) − 200."""

    def __init__(self, random_state: int = 2016, max_depth: int = 12,
                 min_child_weight: int = 1) -> None:
        self.random_state = random_state
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight

    def fit(self, X: pd.DataFrame, y: Any) -> "LogShiftXGB":
        params = {'min_child_weight': self.min_child_weight, 'eta': 0.01, 'colsample_bytree': 0.5,
                  'max_depth': self.max_depth, 'subsample': 0.8, 'alpha': 1, 'gamma': 1,
                  'seed': self.random_state, 'nthread': N_JOBS}
        xgtrain = xgb.DMatrix(X, label=np.log(pd.Series(np.asarray(y)) + SHIFT))
        self.booster_ = xgb.train(params, xgtrain, ROUNDS)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.exp(self.booster_.predict(xgb.DMatrix(X))) - SHIFT


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("encode", AuthorEncode()), ("model", LogShiftXGB())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    if "encode" in pipeline.named_steps:
        pipeline.set_params(encode__first_part=len(train))
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    model.fit(features.iloc[:len(train)], train[TARGET].to_numpy())
    predicted = model.predict(features.iloc[len(train):])
    return RunResult(float(mean_absolute_error(held[TARGET], predicted)), held.index.to_numpy(), predicted)
