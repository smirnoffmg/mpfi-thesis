"""CES adapter: Kaggle kernel seiya1998/lgbm-with-random-projection-and-aggregate-lb-1-41 (E70, 06.11.2026).

santander-value-prediction-challenge: the value of a customer's transactions, scored by
RMSLE. The author's script re-expressed as a scikit-learn Pipeline; the script is not
executed. Line numbers are those of original/lgbm-with-random-projection-and-aggregate-lb-1-41.py.

  features — lines 12–119: ID dropped (12, 15); columns with standard deviation 0 on the
             training part removed (21–30); every column equal to an earlier one on the
             training part removed (35–56, the author's pairwise np.array_equal scan, here
             found by grouping identical columns: the same columns go); the aggregates of
             lines 62–91 per row — weight_count (the row's non-zero values weighted by each
             column's non-zero share on the training part), count_not0, sum (of the columns
             and the two aggregates before it, as the author's line 75 sums them), and var,
             mean, std, max, min of the non-zero values; then 100 components of a
             SparseRandomProjection (lines 100–116) of the columns left after line 56. The
             author fits the projection on train and test together; it reads only the
             number of columns from them, so fitting it on the training part gives the same
             matrix. The author leaves the projection unseeded (01.11 a): it takes the run's
             seed.
  model    — LightGBM regression on log1p(target) (line 13) with the author's parameters
             (lines 126–137: 40 leaves, lr 0.005, feature_fraction 0.5, bagging_fraction 0.7,
             "bagging_frequency" 5 — not a LightGBM name, so no bagging, as written —
             bagging_seed and seed 42 replaced by the run's seed), up to 5000 rounds,
             stopping after 100 on RMSE of a 20 % split (train_test_split random_state 42,
             the author's fixed seed, line 123); predictions expm1 at the best iteration
             (line 148).

Not carried over: the printouts and the submission file (lines 155–158).
Behaviour on today's libraries (20.10/7): LightGBM 4 takes early stopping as a callback.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), RMSLE on
the expm1 predictions, which are what the author submits.
"""

import os
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn import random_projection
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.metrics import mean_squared_log_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "seiya1998/lgbm-with-random-projection-and-aggregate-lb-1-41"
COMPETITION = "santander-value-prediction-challenge"
TASK = "regression"
TARGET = "target"
METRIC = "rmsle"
MSS_COLUMNS = ("f190486d6", "024c577b9", "5c6487af1")  # 20.10/4
# The LightGBM settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("num_leaves", "min_child_samples")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
N_COMPONENTS = 100
PARAMS = {
    "objective": "regression", "metric": "rmse", "learning_rate": 0.005,
    "bagging_fraction": 0.7, "feature_fraction": 0.5, "bagging_frequency": 5,
    "verbosity": -1,
}


def _duplicates(X: pd.DataFrame) -> list[str]:
    """Columns equal (np.array_equal) to an earlier column, as lines 41–50 collect them."""
    seen: set[bytes] = set()
    out = []
    for column in X.columns:
        key = (X[column].to_numpy(dtype=np.float64) + 0.0).tobytes()
        if key in seen:
            out.append(column)
        seen.add(key)
    return out


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Lines 12–119: drops fitted on the training part, row aggregates, random projection."""

    def __init__(self, n_components: int = N_COMPONENTS, random_state: int = 0) -> None:
        self.n_components = n_components
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        X = X.drop(columns=["ID"])
        self.constant_ = [c for c in X.columns if X[c].std() == 0]
        X = X.drop(columns=self.constant_)
        self.duplicate_ = _duplicates(X)
        X = X.drop(columns=self.duplicate_)
        self.columns_ = list(X.columns)
        self.weight_ = ((X != 0).sum() / len(X)).values
        self.projection_ = random_projection.SparseRandomProjection(
            n_components=self.n_components, random_state=self.random_state
        ).fit(X)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X[self.columns_].reset_index(drop=True)
        nonzero = X[X != 0]
        out = X.copy()
        out["weight_count"] = (nonzero * self.weight_).sum(axis=1)
        out["count_not0"] = (out != 0).sum(axis=1)
        out["sum"] = out.sum(axis=1)
        out["var"] = nonzero.var(axis=1)
        out["mean"] = nonzero.mean(axis=1)
        out["std"] = nonzero.std(axis=1)
        out["max"] = nonzero.max(axis=1)
        out["min"] = nonzero.min(axis=1)
        rp = pd.DataFrame(self.projection_.transform(X))
        rp.columns = [f"RandomProjection{i}" for i in range(self.n_components)]
        return pd.concat([out, rp], axis=1)


class EarlyStoppedLightGBM(RegressorMixin, BaseEstimator):
    """Lines 123–148: lgb.train on log1p(target), stopping on a fixed 20 % split."""

    def __init__(self, num_leaves: int = 40, min_child_samples: int = 20,
                 stopping_rounds: int = 100, valid_seed: int = 42, random_state: int = 0) -> None:
        self.num_leaves = num_leaves
        self.min_child_samples = min_child_samples
        self.stopping_rounds = stopping_rounds
        self.valid_seed = valid_seed
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "EarlyStoppedLightGBM":
        y = np.log1p(np.asarray(y))
        dev_X, val_X, dev_y, val_y = train_test_split(
            X, y, test_size=0.2, random_state=self.valid_seed
        )
        params = {**PARAMS, "num_leaves": self.num_leaves,
                  "min_child_samples": self.min_child_samples,
                  "bagging_seed": self.random_state, "seed": self.random_state,
                  "num_threads": N_JOBS}
        self.booster_ = lgb.train(
            params, lgb.Dataset(dev_X, label=dev_y), 5000,
            valid_sets=[lgb.Dataset(val_X, label=val_y)],
            callbacks=[lgb.early_stopping(self.stopping_rounds, verbose=False)],
        )
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.expm1(self.booster_.predict(X, num_iteration=self.booster_.best_iteration))


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", EarlyStoppedLightGBM())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    predicted = pipeline.predict(features.loc[test])
    metric = float(np.sqrt(mean_squared_log_error(frame.loc[test, TARGET], predicted)))
    return RunResult(metric, frame.index[test].to_numpy(), predicted)
