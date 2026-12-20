"""CES adapter: Kaggle kernel jiashenliu/different-classifier-showcase-and-question (E70, 03.11.2026).

allstate-claims-severity: the loss of an insurance claim. The notebook's submitted model
re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell numbers are
those of different-classifier-showcase-and-question.ipynb.

  encode — without id (cells 5, 33), every one of the 116 categorical columns replaced by
           its pandas.factorize(sort=True) codes, the 14 numeric columns kept, in the
           order of the table (cells 18, 20, 33). The author factorizes the training table
           and the test table each on its own (cells 18, 33), so a code means a different
           category in the two tables wherever their sets of categories differ; kept: the
           step is stateless and codes whatever part it is given — the training part in
           fit, the holdout in predict.
  model  — xgb.train for 750 rounds (seed 0, colsample_bytree 0.7, subsample 0.7, eta
           0.075, reg:linear, max_depth 6, min_child_weight 1, eval_metric mae) on
           log(loss), predictions exp(·) (cells 15, 30, 34, 35).

Not carried over: summaries and QQ plots of the target (cells 11, 13, 15), the author's
own 80/20 validation (cells 8, 15, 18, 20, 21, 30: three sklearn regressors and the same
XGBoost scored on random_state 42; only its parameters are the submission's), the typed-in
MAE of two models run elsewhere and the bar chart (cells 23, 24), the submission file
(cell 36). The model refitted on the whole train in cells 33–35 is the only submission.

The author's seed is 0; here the run's model seed. Today's xgboost (20.10/7):
'reg:linear' is an alias of 'reg:squarederror'; default hist trees.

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

NAME = "jiashenliu/different-classifier-showcase-and-question"
COMPETITION = "allstate-claims-severity"
TASK = "regression"
TARGET = "loss"
METRIC = "mae"
MSS_COLUMNS = ("cat80", "cat79", "cat100")  # 20.10/4
# The XGBoost settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "min_child_weight")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
ROUNDS = 750


class FactorizeEachPart(BaseEstimator, TransformerMixin):
    """Cells 18, 20, 33: sorted factorize codes of the rows given, numeric columns as they are."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "FactorizeEachPart":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.drop(columns=["id"], errors="ignore").copy()
        for column in [c for c in df.columns if c.startswith("cat")]:
            df[column] = pd.factorize(df[column], sort=True)[0]
        return df


class LogXGB(RegressorMixin, BaseEstimator):
    """Cells 30, 34, 35: xgb.train on log(loss), exp of the prediction."""

    def __init__(self, random_state: int = 0, max_depth: int = 6, min_child_weight: float = 1) -> None:
        self.random_state = random_state
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight

    def fit(self, X: pd.DataFrame, y: Any) -> "LogXGB":
        params = {
            'seed': self.random_state,
            'colsample_bytree': 0.7,
            'subsample': 0.7,
            'learning_rate': 0.075,
            'objective': 'reg:linear',
            'max_depth': self.max_depth,
            'min_child_weight': self.min_child_weight,
            'eval_metric': 'mae',
            'nthread': N_JOBS,
        }
        dtrain = xgb.DMatrix(np.array(X), label=np.log(np.asarray(y)))
        self.booster_ = xgb.train(params, dtrain, ROUNDS, verbose_eval=50)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.exp(self.booster_.predict(xgb.DMatrix(np.array(X))))


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("encode", FactorizeEachPart()), ("model", LogXGB())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    pipeline.fit(train.drop(columns=[TARGET]), train[TARGET].to_numpy())
    predicted = pipeline.predict(held.drop(columns=[TARGET]))
    metric = float(mean_absolute_error(held[TARGET], predicted))
    return RunResult(metric, held.index.to_numpy(), predicted)
