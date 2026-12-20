"""CES adapter: Kaggle kernel anokas/simple-xgboost-starter-1335-lb (E70, 06.11.2026).

allstate-claims-severity: the loss of an insurance claim. The script's model
re-expressed as a scikit-learn Pipeline; the script is not executed. Line numbers are
those of simple-xgboost-starter-1335-lb.py.

  features — every column whose name contains "cont", in the frame's order (lines
             9–15), then for every "cat" column with exactly two distinct values in the
             training rows a boolean "<cat>_numeric": the row equals the first value
             met in the training rows (lines 17–22). Columns and values are taken from
             the training rows in fit, as the author takes them from train.csv; the test
             rows are coded with them.
  model    — xgb.train with eta 0.0202048, colsample_bylevel 0.9, subsample 0.9,
             silent 1 (ignored by today's xgboost), up to 1000 rounds, stopping after 20
             on the RMSE of a tenth of the training rows split off with random_state 4242
             (lines 27–42); predict with the full booster (line 44), as Booster.predict
             does without iteration_range, today and in 2016.

The author sets no booster seed (xgboost's default 0); here the run's model seed. The
split seed 4242 is the author's and stays fixed. nthread is capped at CES_N_JOBS.
Not carried over: the submission file (lines 46–49).

The MSS columns (cat79, cat80: 4 levels; cat100: 15) are not two-valued, so none of
them reaches the model, perturbed or not.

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
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "anokas/simple-xgboost-starter-1335-lb"
COMPETITION = "allstate-claims-severity"
TASK = "regression"
TARGET = "loss"
METRIC = "mae"
MSS_COLUMNS = ("cat80", "cat79", "cat100")  # 20.10/4
# The booster settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("eta", "subsample")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Lines 9–22: continuous columns and two-valued categories as booleans."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        self.usecols_ = [c for c in X.columns if 'cont' in c]
        self.binary_ = {}
        for c in X.columns:
            if 'cat' in c:
                if len(X[c].unique()) == 2:
                    self.binary_[c] = X[c].unique()[0]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X[self.usecols_].copy()
        for c, uni in self.binary_.items():
            out[c + '_numeric'] = (X[c].values == uni)
        return out


class EarlyStoppedXGB(RegressorMixin, BaseEstimator):
    """Lines 27–44: xgb.train with early stopping on a fixed tenth of the training rows."""

    def __init__(self, eta: float = 0.0202048, subsample: float = 0.9,
                 colsample_bylevel: float = 0.9, num_boost_round: int = 1000,
                 early_stopping_rounds: int = 20, valid_seed: int = 4242,
                 random_state: int = 0) -> None:
        self.eta = eta
        self.subsample = subsample
        self.colsample_bylevel = colsample_bylevel
        self.num_boost_round = num_boost_round
        self.early_stopping_rounds = early_stopping_rounds
        self.valid_seed = valid_seed
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "EarlyStoppedXGB":
        x_train, x_valid, y_train, y_valid = train_test_split(
            X, y, test_size=0.1, random_state=self.valid_seed)
        d_train = xgb.DMatrix(x_train, y_train)
        d_valid = xgb.DMatrix(x_valid, y_valid)
        params = {'eta': self.eta, 'colsample_bylevel': self.colsample_bylevel,
                  'subsample': self.subsample, 'silent': 1, 'seed': self.random_state,
                  'nthread': N_JOBS}
        watchlist = [(d_train, 'train'), (d_valid, 'valid')]
        self.booster_ = xgb.train(params, d_train, self.num_boost_round, evals=watchlist,
                                  early_stopping_rounds=self.early_stopping_rounds,
                                  verbose_eval=False)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.booster_.predict(xgb.DMatrix(X))


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", EarlyStoppedXGB())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    pipeline.fit(train.drop(columns=[TARGET]), train[TARGET])
    predicted = pipeline.predict(held.drop(columns=[TARGET]))
    metric = float(mean_absolute_error(held[TARGET], predicted))
    return RunResult(metric, held.index.to_numpy(), predicted)
