"""CES adapter: Kaggle kernel rooshroosh/lightgbm-baseline-1-49-lb (E70, 01.11.2026).

santander-value-prediction-challenge: the value of a customer's transactions. The
notebook's pipeline re-expressed as a scikit-learn Pipeline; the notebook is not
executed. Cell numbers are those of lightgbm-baseline-1-49-lb.ipynb.

  select   — ID and target dropped (cells 11–12); every other column of the table is a
             feature, in the table's order (cell 16 passes train.values).
  model    — log1p of the target (cell 11); ten folds of the training rows in order,
             without shuffling (sklearn.cross_validation.KFold(n, n_folds=10,
             random_state=1), cells 14 and 16: random_state does nothing without shuffle);
             on each fold LightGBM gbdt regression, rmse, max_depth 8, 32 leaves,
             feature_fraction 0.8, bagging_fraction 0.8, lr 0.001 (cell 15), up to 30000
             rounds, stopping after 300 on the held-out fold with the training fold also
             in valid_sets (cell 16); each fold model predicts the holdout, back through
             exp(p) − 1, and the ten predictions are averaged (cells 16–18, the submission).

bagging_fraction without bagging_freq draws no bags, as in the author's LightGBM; kept.
The fold model predicts at its best iteration (Booster.predict with no num_iteration).

Seeds: the author sets no LightGBM seed, so his run uses LightGBM's default seeds
(feature_fraction_seed 2 and the rest). Model seed 0 is that run: no seed is passed.
Model seed s > 0 passes LightGBM's master seed s, which re-derives the others; the E71
noise run of the original adds 'seed': 1 to the author's params, the same as s = 1.
The folds have no seed (no shuffling) and do not move.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
sklearn.cross_validation is gone, model_selection.KFold(n_splits=10) gives the same
contiguous folds; early_stopping_rounds and verbose_eval of lgb.train are LightGBM 4
callbacks (which skip the training set when they decide to stop).

Not carried over: head/dtypes/shape/describe printouts (cells 6–10, 13), fold timing
prints, and the submission file.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
RMSLE (the competition's), predictions are target values.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load (4459 × 4993).
"""

import os
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "rooshroosh/lightgbm-baseline-1-49-lb"
COMPETITION = "santander-value-prediction-challenge"
TASK = "regression"
TARGET = "target"
METRIC = "rmsle"
MSS_COLUMNS = ("f190486d6", "024c577b9", "5c6487af1")  # 20.10/4
# The fold boosters are built in fit; mpfi moves their settings by these names (PPS).
MODEL_PARAMS = ("num_leaves", "max_depth")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
LGBM_PARAMS = {
    "task": "train", "boosting_type": "gbdt", "objective": "regression", "metric": "rmse",
    "feature_fraction": 0.8, "bagging_fraction": 0.8, "learning_rate": 0.001, "verbose": 0,
}


class AuthorColumns(BaseEstimator, TransformerMixin):
    """Cells 11–12: everything but ID, in the table's order."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorColumns":
        self.columns_ = [c for c in X.columns if c != "ID"]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.columns_]


class FoldLightGBM(RegressorMixin, BaseEstimator):
    """Cells 14–18: ten LightGBM fold models on log1p, averaged after exp − 1."""

    def __init__(self, max_depth: int = 8, num_leaves: int = 32, n_folds: int = 10,
                 num_boost_round: int = 30000, stopping_rounds: int = 300,
                 random_state: int = 0) -> None:
        self.max_depth = max_depth
        self.num_leaves = num_leaves
        self.n_folds = n_folds
        self.num_boost_round = num_boost_round
        self.stopping_rounds = stopping_rounds
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "FoldLightGBM":
        names = list(X.columns)
        values = X.to_numpy()
        target = np.log1p(np.asarray(y, dtype=float))
        params = {**LGBM_PARAMS, "max_depth": self.max_depth, "num_leaves": self.num_leaves,
                  "num_threads": N_JOBS}
        if self.random_state:
            params["seed"] = self.random_state
        self.boosters_ = []
        for train_idx, val_idx in KFold(n_splits=self.n_folds).split(values):
            lgtrain = lgb.Dataset(values[train_idx], target[train_idx], feature_name=names)
            lgvalid = lgb.Dataset(values[val_idx], target[val_idx], feature_name=names)
            self.boosters_.append(lgb.train(
                params, lgtrain, num_boost_round=self.num_boost_round,
                valid_sets=[lgtrain, lgvalid], valid_names=["train", "valid"],
                callbacks=[lgb.early_stopping(self.stopping_rounds, verbose=False)],
            ))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        values = X.to_numpy()
        return np.array([np.exp(b.predict(values)) - 1 for b in self.boosters_]).mean(axis=0)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("select", AuthorColumns()), ("model", FoldLightGBM())])


def rmsle(y: Any, y0: Any) -> float:
    return float(np.sqrt(np.mean(np.power(np.log1p(y) - np.log1p(y0), 2))))


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    predicted = pipeline.predict(features.loc[test])
    return RunResult(rmsle(frame.loc[test, TARGET], predicted), frame.index[test].to_numpy(), predicted)
