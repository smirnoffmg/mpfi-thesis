"""CES adapter: Kaggle kernel jondavidorr/hyperparameter-tuned-random-forest-regressor (E70, 05.11.2026).

santander-value-prediction-challenge: the value of a customer's transactions, scored by
RMSLE. The notebook's last submission (cell 69, 21.10/1) re-expressed as a scikit-learn
Pipeline; the notebook is not executed. Cell numbers are those of the .ipynb.

  select — the columns of the training rows that are not all zero (cell 32), without ID
           (cell 35), whose share of zeros on the training rows is below 0.7 (cells 36,
           62, 68), in the order of the table. The threshold is typed in by the author
           after the EDA of cells 37–41 and 60 on the full Kaggle train (04.11 j).
  model  — 10-fold KFold with shuffle (cell 69): in each fold a RandomForestRegressor
           (200 trees, max_depth 30, max_features 'sqrt', min_samples_leaf 2,
           min_samples_split 5, bootstrap; the author's tuned set of cells 56–57, typed in)
           is fitted on the fold's training rows against log(target + 1) and predicts the
           test rows; the ten log predictions are summed from 0 in fold order, divided by
           10 and returned as exp(.) − 1. The fold scores the author prints are not
           computed here (they do not reach the submission). KFold and the forests are
           unseeded in the notebook; both take the run's model seed (01.11 a). criterion
           'mse' is 'squared_error' in today's scikit-learn and min_impurity_split is gone
           (20.10/7). The forest fits on CES_N_JOBS threads and predicts on one
           (ces_runner.adapter.predict_forests_on_one_thread), as the author's n_jobs=1.

Not carried over: EDA, statistics and plots (cells 7–41, 61, 63–67); the earlier
submissions of cells 45–46 (default forest on all non-zero columns) and 59 (the tuned
forest on all non-zero columns), the split and the two forests of cells 52–56 that only
print a hold-out RMSE; the search grid of cell 50, whose RandomizedSearchCV is commented
out (cell 52). The kernel ends with cell 69, its last submission.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
RMSLE, predictions in the target's units.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_log_error
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "jondavidorr/hyperparameter-tuned-random-forest-regressor"
COMPETITION = "santander-value-prediction-challenge"
TASK = "regression"
TARGET = "target"
METRIC = "rmsle"
MSS_COLUMNS = ("f190486d6", "024c577b9", "5c6487af1")  # 20.10/4
# The forest settings live inside the fold wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "min_samples_leaf")
SPLIT_SEED = kaggle.SPLIT_SEED
KEY = "ID"

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


class ZeroShareSelect(BaseEstimator, TransformerMixin):
    """Cells 32–36, 62, 68: non-zero columns of the training rows with under 70 % zeros."""

    def __init__(self, max_zero_share: float = 0.7) -> None:
        self.max_zero_share = max_zero_share

    def fit(self, X: pd.DataFrame, y: Any = None) -> "ZeroShareSelect":
        nz = [c for c in X.columns if (X[c] != 0).any() and c != KEY]
        share = (X[nz].values == 0).mean(axis=0)
        self.columns_ = [c for c, s in zip(nz, share) if s < self.max_zero_share]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.columns_]


class FoldAveragedForest(RegressorMixin, BaseEstimator):
    """Cell 69: ten forests on the folds of a shuffled KFold, log target, mean of logs."""

    def __init__(self, n_splits: int = 10, n_estimators: int = 200, max_depth: int = 30,
                 max_features: str = "sqrt", min_samples_leaf: int = 2,
                 min_samples_split: int = 5, random_state: int = 0) -> None:
        self.n_splits = n_splits
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.max_features = max_features
        self.min_samples_leaf = min_samples_leaf
        self.min_samples_split = min_samples_split
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "FoldAveragedForest":
        X = X.reset_index(drop=True)
        log_y = np.log(pd.Series(np.asarray(y)) + 1)
        folds = KFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        self.models_ = []
        for dev_index, _ in folds.split(X):
            model = RandomForestRegressor(
                bootstrap=True, criterion="squared_error", max_depth=self.max_depth,
                max_features=self.max_features, max_leaf_nodes=None,
                min_impurity_decrease=0.0, min_samples_leaf=self.min_samples_leaf,
                min_samples_split=self.min_samples_split, min_weight_fraction_leaf=0.0,
                n_estimators=self.n_estimators, n_jobs=N_JOBS, oob_score=False,
                random_state=self.random_state, verbose=0, warm_start=False,
            )
            model.fit(X.loc[dev_index], log_y.loc[dev_index])
            self.models_.append(model)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        total: Any = 0
        for model in self.models_:
            total = total + model.predict(X)
        return np.exp(total / self.n_splits) - 1


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("select", ZeroShareSelect()), ("model", FoldAveragedForest())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    predictions = pipeline.predict(features.loc[test])
    truth = frame.loc[test, TARGET].to_numpy()
    metric = np.sqrt(mean_squared_log_error(truth, np.clip(predictions, 0, None)))
    return RunResult(float(metric), frame.index[test].to_numpy(), predictions)
