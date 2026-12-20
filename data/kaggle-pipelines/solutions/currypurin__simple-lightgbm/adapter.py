"""CES adapter: Kaggle kernel currypurin/simple-lightgbm (E70, 03.11.2026).

home-credit-default-risk: whether a client will have payment difficulties. The
notebook's model re-expressed as a scikit-learn Pipeline; the notebook is not executed.
Cell numbers are those of the .ipynb.

  select   — the three columns EXT_SOURCE_1, EXT_SOURCE_2, EXT_SOURCE_3 of the
             application table, in this order (cell 7); gaps are left to LightGBM.
  model    — LGBMClassifier(objective='binary', metric='auc') with LightGBM's other
             defaults (cell 11), fitted on 80 % of the rows it is given and stopping after
             50 rounds without AUC gain on the other 20 %, split by train_test_split with
             test_size 0.2, random_state 42 (cell 10); predictions at the best iteration
             (cells 11, 13).

The author gives LightGBM no seed; with its default settings nothing in the booster is
drawn, but the booster is seeded with the run's model seed as decision 01.11a asks, the
original with 0 (author run) and 1 (noise run). The validation split keeps the author's
random_state 42 on every run, as the author fixed it. LightGBM 4 takes early stopping as
a callback, not as the fit argument early_stopping_rounds (20.10/7); verbose=5 only printed
the AUC every five rounds.

Not carried over: listing the input folder and looking at the data (cells 0, 2–6, 8), the
validation predictions printed (cell 12), the submission file (cells 13–15).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).

Data: the competition's training frame as check-data built it (E65), application table
only, cached as <data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "currypurin/simple-lightgbm"
COMPETITION = "home-credit-default-risk"
TASK = "binary"
TARGET = "TARGET"
METRIC = "roc_auc"
MSS_COLUMNS = ("DAYS_BIRTH", "DAYS_ID_PUBLISH", "DAYS_EMPLOYED")  # 20.10/4
# The LightGBM settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("num_leaves", "min_child_samples")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
COLUMNS = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


class SelectColumns(BaseEstimator, TransformerMixin):
    def __init__(self, columns: list[str] | None = None) -> None:
        self.columns = columns

    def fit(self, X: pd.DataFrame, y: Any = None) -> "SelectColumns":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.loc[:, list(self.columns or COLUMNS)]


class EarlyStoppedLightGBM(ClassifierMixin, BaseEstimator):
    """Cells 10–11: stopping on a 20 % split (random_state 42) of the rows it is given."""

    def __init__(self, stopping_rounds: int = 50, valid_seed: int = 42, random_state: int = 0,
                 num_leaves: int = 31, min_child_samples: int = 20) -> None:
        self.stopping_rounds = stopping_rounds
        self.valid_seed = valid_seed
        self.random_state = random_state
        self.num_leaves = num_leaves
        self.min_child_samples = min_child_samples

    def fit(self, X: pd.DataFrame, y: Any) -> "EarlyStoppedLightGBM":
        X_fit, X_valid, y_fit, y_valid = train_test_split(
            X, y, test_size=0.2, random_state=self.valid_seed
        )
        self.model_ = lgb.LGBMClassifier(
            objective="binary", metric="auc", random_state=self.random_state, n_jobs=N_JOBS,
            num_leaves=self.num_leaves, min_child_samples=self.min_child_samples, verbose=-1,
        )
        self.model_.fit(X_fit, y_fit, eval_set=[(X_valid, y_valid)],
                        callbacks=[lgb.early_stopping(self.stopping_rounds, verbose=False)])
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict_proba(X, num_iteration=self.model_.best_iteration_)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def build_pipeline() -> Pipeline:
    return Pipeline([("select", SelectColumns()), ("model", EarlyStoppedLightGBM())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    probabilities = pipeline.predict_proba(features.loc[test])[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
