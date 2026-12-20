"""CES adapter: Kaggle kernel chaosmail/the-first-kaggle-submission (E70, 04.11.2026).

allstate-claims-severity: the loss of an insurance claim. The notebook's model
re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell numbers are
those of the-first-kaggle-submission.ipynb.

  encode — cell 17 (`transform_x`): id and loss dropped; every string column coded by a
           LabelEncoder fitted on the training part (phase "train", cell 18); in the
           holdout (phase "test", cell 24) a label the training part lacks is replaced
           by the first entry of the column's list of training labels, then coded.
           Numeric columns pass as they are, in their place. The target is used as is
           (cell 17 `transform_y` and `inverse_transform_y` are identities).
  model  — xgb.train with eta 0.01, subsample 0.5, colsample_bytree 0.5, max_depth 6,
           min_child_weight 3, 100 rounds (cell 23), here XGBRegressor with the same
           settings; the author's seed 0, here the run's model seed. Prediction of the
           holdout (cell 25).

The author's list of training labels is `list(set(X[cat]))`, whose order follows
Python's string hashing, randomised per process: which label replaces an unseen one is an
unseeded random step (01.11 a). Here the list is the sorted labels permuted by
RandomState(model seed), one fresh generator per column; the E71 original gets the same
line with seed 0 (author run) and 1 (noise run). On the shared holdout 15 of 20000 rows
carry a label the training part lacks (cat89, cat101, cat103, cat109, cat113, cat114,
cat116).

Not carried over: head/describe/print cells (4, 5, 7, 8, 10, 11, 15), the sample
submission read (3) and the submission file (26).

Today's xgboost and pandas (20.10/7): objective reg:linear, which xgboost 3.4.1 still
accepts as the deprecated name of reg:squarederror; the defaults otherwise are those of
xgboost 3.4.1 (hist trees, base_score estimated from the target instead of 0.5); strings
are read as str columns, which select_dtypes(include=object) still selects.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
MAE (the competition's), predictions are losses.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBRegressor

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "chaosmail/the-first-kaggle-submission"
COMPETITION = "allstate-claims-severity"
TASK = "regression"
TARGET = "loss"
METRIC = "mae"
MSS_COLUMNS = ("cat80", "cat79", "cat100")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


def _features(X: pd.DataFrame) -> pd.DataFrame:
    return X.drop(columns=["id", TARGET], errors="ignore")


class AuthorEncode(BaseEstimator, TransformerMixin):
    """Cell 17: label codes fitted on the training part, unseen labels as the first label."""

    def __init__(self, random_state: int = 0) -> None:
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorEncode":
        X = _features(X)
        self.labels_: dict[str, list[Any]] = {}
        self.encoders_: dict[str, LabelEncoder] = {}
        for cat in X.select_dtypes(include=["object", "str"]).columns:
            order = np.random.RandomState(self.random_state).permutation(sorted(set(X[cat])))
            self.labels_[cat] = list(order)
            self.encoders_[cat] = LabelEncoder().fit(X[cat])
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = _features(X).copy()
        for cat, labels in self.labels_.items():
            known = set(labels)
            mask = X[cat].apply(lambda x: x not in known)
            X.loc[mask, cat] = labels[0]
            X[cat] = self.encoders_[cat].transform(X[cat])
        return X


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    model = XGBRegressor(
        learning_rate=0.01, subsample=0.5, colsample_bytree=0.5, objective="reg:linear",
        max_depth=6, min_child_weight=3, n_estimators=100, n_jobs=N_JOBS,
    )
    return Pipeline([("encode", AuthorEncode()), ("model", model)])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    pipeline.fit(train.drop(columns=[TARGET]), train[TARGET].to_numpy())
    predicted = pipeline.predict(held.drop(columns=[TARGET]))
    metric = float(mean_absolute_error(held[TARGET], predicted))
    return RunResult(metric, held.index.to_numpy(), predicted)
