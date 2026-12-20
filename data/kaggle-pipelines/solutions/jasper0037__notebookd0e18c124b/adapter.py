"""CES adapter: Kaggle kernel jasper0037/notebookd0e18c124b (E70, 01.11.2026).

bioresponse: whether a molecule elicits a biological response. The notebook writes three
submissions — a logistic regression (cell 2), a LightGBM (cell 4) and a LightGBM on its
300 most important features with clipped probabilities (cell 6). The last one is also the
one the author names best ("Optimized", private 0.42310, cell 1), so it is carried over
(21.10/1). It is re-expressed here as a scikit-learn Pipeline; the notebook is not
executed. Cell numbers are those of notebookd0e18c124b.ipynb.

  data   — every descriptor as is, the first column (Activity) the target (cell 4).
  select — an LGBMClassifier(n_estimators 500, learning_rate 0.05, random_state 42) on all
           features; its split-count importances (`feature_importances_`, LightGBM's
           default `importance_type` split) ordered by `np.argsort`, the last 300 kept, in
           that order (cell 6, `model_full`, `top_300_features`).
  model  — LGBMClassifier with the same settings on the 300 columns; P(Activity = 1)
           clipped to [0.001, 0.999] (cell 6, `model_selected`).

Both LightGBM models carry the run's model seed in place of the author's 42. With LightGBM's
defaults (no bagging, no feature sampling) the seed draws nothing, so it may change nothing.

Not carried over: the logistic regression of cell 2 and the full-feature LightGBM of cell 4,
whose submissions are earlier and not the chosen one (the full-feature model is refitted
in cell 6 as `model_full`, which is carried over as the selector); the submission files
and printouts; the clip of cell 4's predictions, which nothing reads.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC on the clipped probabilities, predictions are labels at the training part's
class share (20.10/5).
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "jasper0037/notebookd0e18c124b"
COMPETITION = "bioresponse"
TASK = "binary"
TARGET = "Activity"
METRIC = "roc_auc"
MSS_COLUMNS = ("D27", "D15", "D19")  # 20.10/4
# The LightGBM settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("num_leaves", "min_child_samples")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
AUTHOR_SEED = 42
N_ESTIMATORS = 500
LEARNING_RATE = 0.05
N_TOP = 300
CLIP = (0.001, 0.999)


def _lightgbm(random_state: int, num_leaves: int = 31, min_child_samples: int = 20) -> LGBMClassifier:
    # num_leaves 31 and min_child_samples 20 are LightGBM's defaults, which the author leaves unset.
    return LGBMClassifier(n_estimators=N_ESTIMATORS, learning_rate=LEARNING_RATE,
                          random_state=random_state, num_leaves=num_leaves,
                          min_child_samples=min_child_samples, n_jobs=N_JOBS, verbose=-1)


class TopImportance(BaseEstimator, TransformerMixin):
    """Cell 6, `model_full`: the 300 columns a full LightGBM splits on most."""

    def __init__(self, n_features: int = N_TOP, random_state: int = AUTHOR_SEED) -> None:
        self.n_features = n_features
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "TopImportance":
        full = _lightgbm(self.random_state).fit(X, y)
        importances = full.feature_importances_
        names = X.columns
        self.columns_ = [names[i] for i in np.argsort(importances)[-self.n_features:]]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.columns_]


class ClippedLightGBM(ClassifierMixin, BaseEstimator):
    """Cell 6, `model_selected`: LightGBM on the selected columns, probabilities clipped."""

    def __init__(self, random_state: int = AUTHOR_SEED, num_leaves: int = 31,
                 min_child_samples: int = 20) -> None:
        self.random_state = random_state
        self.num_leaves = num_leaves
        self.min_child_samples = min_child_samples

    def fit(self, X: pd.DataFrame, y: Any) -> "ClippedLightGBM":
        self.model_ = _lightgbm(self.random_state, self.num_leaves, self.min_child_samples)
        self.model_.fit(X, y)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        positive = np.clip(self.model_.predict_proba(X)[:, 1], *CLIP)
        return np.column_stack([1 - positive, positive])


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("select", TopImportance()), ("model", ClippedLightGBM())])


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
