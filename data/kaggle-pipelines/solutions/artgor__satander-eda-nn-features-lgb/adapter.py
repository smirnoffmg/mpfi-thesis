"""CES adapter: Kaggle kernel artgor/satander-eda-nn-features-lgb (E70, 31.10.2026).

santander-value-prediction-challenge: the value of a customer's transactions. The
notebook writes one submission, lgb.csv (cell 50), from the ten-fold LightGBM on the
nearest-neighbour features (cell 49); that model is re-expressed here as a scikit-learn
Pipeline; the notebook is not executed. Cell numbers are those of
satander-eda-nn-features-lgb.ipynb.

  select   — columns from the third of train.csv on (all features: ID and target come
             first) whose count of zeros reaches 4459 · 0.98 dropped (cells 21–22: the
             author's row count of the whole train.csv, so on the training part of 3567
             rows no column reaches it and nothing is dropped — kept as written); ID
             dropped (cell 24).
  nn       — NearestNeighbors (5 neighbours, euclidean, n_jobs −1) fitted on the training
             rows and the rows to predict together (cells 40–41: df = concat(X, X_test));
             every row gets the mean, max and min distance to its 3 nearest rows of that
             set, itself included, appended after its columns (cells 42–44, 46–47). The
             step is given the rows it will predict (`unlabeled`, set by `run`) and fits
             on the training rows plus them, as the author does.
  model    — log1p of the target; KFold(10) without shuffling over the training rows
             (cell 1); in each fold LightGBM gbdt, regression, lr 0.02, max_depth 13,
             144 leaves, feature_fraction 0.9, bagging_fraction 0.8 every 5 iterations,
             up to 2000 rounds, stopping after 100 on the fold's RMSE (params of cell 45,
             loop of cell 49); the ten predictions go back through expm1 and are averaged
             (cells 49–50).

Seeds: the author sets none, so LightGBM's default seeds apply (data 1, feature_fraction 2,
bagging 3, drop 4, objective 5, extra 6); the run's model seed s moves each by s, so s = 0
is the author's run. KFold is unshuffled and draws nothing. Threads: CES_N_JOBS (the
author's num_threads 16).

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
LightGBM 4 takes early stopping as a callback; NearestNeighbors takes n_neighbors by
name. In cell 21 a column without a single zero would raise IndexError in the author's
comprehension; here it counts zero zeros (none such in the training part).

Not carried over: shape/head/plots and the unique-value and zero-count printouts (cells
4–19), the Ridge cross-validation (cells 26–28), the trial LightGBM fits on a 20 % split
(cells 30–38 and the fit of cell 45, whose params alone feed cell 49), the per-fold score
printout (cell 49), the submission file (cell 50), seaborn/matplotlib.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
RMSLE (the competition's; the author's own rmsle, cell 27), predictions are target values.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.model_selection import KFold
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "artgor/satander-eda-nn-features-lgb"
COMPETITION = "santander-value-prediction-challenge"
TASK = "regression"
TARGET = "target"
METRIC = "rmsle"
MSS_COLUMNS = ("f190486d6", "024c577b9", "5c6487af1")  # 20.10/4
# The boosters are built in fit; mpfi moves their settings by these names (PPS).
MODEL_PARAMS = ("num_leaves", "max_depth")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
AUTHOR_ROWS = 4459
ZERO_SHARE = 0.98
LGB_SEEDS = {"data_random_seed": 1, "feature_fraction_seed": 2, "bagging_seed": 3,
             "drop_seed": 4, "objective_seed": 5, "extra_seed": 6}
LGB_PARAMS = {"learning_rate": 0.02, "boosting": "gbdt", "objective": "regression",
              "metric": "rmse", "is_training_metric": True, "feature_fraction": 0.9,
              "bagging_fraction": 0.8, "bagging_freq": 5}


def _zero_count(column: pd.Series) -> int:
    return int((column == 0).sum())


class AuthorSelection(BaseEstimator, TransformerMixin):
    """Cells 21–22, 24: mostly-zero columns of the training rows dropped, then ID."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorSelection":
        features = X.drop(columns=["ID"], errors="ignore")
        sparse = {c for c in features.columns
                  if _zero_count(features[c]) >= AUTHOR_ROWS * ZERO_SHARE}
        self.columns_ = [c for c in features.columns if c not in sparse]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.columns_]


class NeighbourDistances(BaseEstimator, TransformerMixin):
    """Cells 40–47: distances to the 3 nearest rows of training plus predicted rows."""

    def __init__(self, unlabeled: pd.DataFrame | None = None, n_jobs: int = -1) -> None:
        self.unlabeled = unlabeled
        self.n_jobs = n_jobs

    def fit(self, X: pd.DataFrame, y: Any = None) -> "NeighbourDistances":
        parts = [X] if self.unlabeled is None else [X, self.unlabeled[X.columns]]
        self.neigh_ = NearestNeighbors(n_neighbors=5, n_jobs=self.n_jobs)
        self.neigh_.fit(pd.concat(parts))
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        dists, _ = self.neigh_.kneighbors(X, n_neighbors=3)
        extra = pd.DataFrame({"mean_dist": dists.mean(axis=1), "max_dist": dists.max(axis=1),
                              "min_dist": dists.min(axis=1)}, index=X.index)
        return pd.concat([X, extra], axis=1)


class FoldLgb(RegressorMixin, BaseEstimator):
    """Cell 49: ten LightGBM, one per unshuffled fold, averaged after expm1."""

    def __init__(self, num_leaves: int = 12**2, max_depth: int = 13, n_splits: int = 10,
                 random_state: int = 0) -> None:
        self.num_leaves = num_leaves
        self.max_depth = max_depth
        self.n_splits = n_splits
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "FoldLgb":
        X_ = np.asarray(X, dtype=np.float64)
        target = np.log1p(np.asarray(y, dtype=np.float64))
        params = {**LGB_PARAMS, "max_depth": self.max_depth, "num_leaves": self.num_leaves,
                  **{k: v + self.random_state for k, v in LGB_SEEDS.items()},
                  "num_threads": N_JOBS, "verbose": -1}
        self.models_ = []
        for train_i, test_i in KFold(n_splits=self.n_splits).split(X_):
            model = lgb.train(
                params, lgb.Dataset(X_[train_i], label=target[train_i]), 2000,
                valid_sets=[lgb.Dataset(X_[test_i], label=target[test_i])],
                callbacks=[lgb.early_stopping(100, verbose=False)],
            )
            self.models_.append(model)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X_ = np.asarray(X, dtype=np.float64)
        prediction = np.zeros(len(X_))
        for model in self.models_:
            prediction += np.expm1(model.predict(X_))
        return prediction / len(self.models_)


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
        ("select", AuthorSelection()),
        ("nn", NeighbourDistances()),
        ("model", FoldLgb()),
    ])


def rmsle(y: Any, y0: Any) -> float:
    return float(np.sqrt(np.mean(np.power(np.log1p(y) - np.log1p(y0), 2))))


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    features = frame.drop(columns=[TARGET])
    held = features.loc[test]
    pipeline = pipeline.set_params(**seeded)
    if "nn" in pipeline.named_steps:
        pipeline.set_params(nn__unlabeled=held)
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    predicted = pipeline.predict(held)
    return RunResult(rmsle(frame.loc[test, TARGET], predicted), frame.index[test].to_numpy(), predicted)
