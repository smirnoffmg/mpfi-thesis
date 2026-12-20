"""CES adapter: Kaggle kernel errrri/eu-biological-response (E70, 26.10.2026).

bioresponse: whether a molecule elicits a biological response. The notebook's one
submission (cells 37–38) comes from `model` as the cross-validation loop of cell 20
leaves it — the LightGBM of the last fold. That model is re-expressed here; the notebook
is not executed. Cell numbers are those of eu-biological-response.ipynb.

  data  — every descriptor as is, Activity the target (cells 14–15).
  model — StratifiedKFold(5, shuffle, random_state 123) over the training rows; on the
          last fold's training part an LGBMClassifier (gbdt, binary, metric auc,
          learning_rate 0.1, 16 leaves, up to 100 000 rounds, importance gain, random
          state 123), stopping after 100 rounds without a better AUC on the fold's
          validation part (cell 20). The training part is passed in eval_set as well;
          LightGBM recognises it as the training data and early stopping ignores it.

The four earlier folds fit models of their own that the submission does not use, so only
the last is fitted. The fold split keeps the author's seed 123; the run's model seed
replaces his model seed. With no bagging and no feature sampling LightGBM draws nothing at
random, so the model seed may change nothing. Early stopping uses the callback API of
LightGBM 4 (`early_stopping_rounds` in `fit` was removed, 20.10/7).

Not carried over: the exploration — summaries, gaps, plots, the importance table and its
filtering (cells 7–10, 21–26), histograms, heatmaps, swarm plots (cells 40–69), KMeans
elbow and clusters (cells 71–74), MinMax scaling and PCA of the training table (cells
76–77) — which comes after the submission and does not feed it; the KFold printout
(cell 18), whose split is not used. The author submits `predict` labels at 0.5; here the
probabilities are kept for the metric.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).
"""

import os
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "errrri/eu-biological-response"
COMPETITION = "bioresponse"
TASK = "binary"
TARGET = "Activity"
METRIC = "roc_auc"
MSS_COLUMNS = ("D27", "D15", "D19")  # 20.10/4
# The LightGBM settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("num_leaves", "min_child_samples")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
AUTHOR_SEED = 123
N_SPLITS = 5
STOPPING_ROUNDS = 100
PARAMS = {
    "boosting_type": "gbdt",
    "objective": "binary",
    "metric": "auc",
    "learning_rate": 0.1,
    "num_leaves": 16,
    "n_estimators": 100000,
    "importance_type": "gain",
}


class LastFoldLightGBM(ClassifierMixin, BaseEstimator):
    """Cell 20: the model of the last stratified fold, stopped early on its validation part."""

    # min_child_samples is LightGBM's default of 20, which the author leaves unset.
    def __init__(self, cv_seed: int = AUTHOR_SEED, random_state: int = AUTHOR_SEED,
                 num_leaves: int = 16, min_child_samples: int = 20) -> None:
        self.cv_seed = cv_seed
        self.random_state = random_state
        self.num_leaves = num_leaves
        self.min_child_samples = min_child_samples

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "LastFoldLightGBM":
        folds = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=self.cv_seed)
        idx_tr, idx_va = list(folds.split(X, y))[-1]
        x_tr, y_tr = X.iloc[idx_tr], y.iloc[idx_tr]
        x_va, y_va = X.iloc[idx_va], y.iloc[idx_va]
        params = {**PARAMS, "num_leaves": self.num_leaves,
                  "min_child_samples": self.min_child_samples}
        self.model_ = lgb.LGBMClassifier(**params, random_state=self.random_state, n_jobs=N_JOBS,
                                         verbose=-1)
        self.model_.fit(x_tr, y_tr, eval_set=[(x_tr, y_tr), (x_va, y_va)],
                        callbacks=[lgb.early_stopping(STOPPING_ROUNDS, verbose=False)])
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        return self.model_.predict_proba(X)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("model", LastFoldLightGBM())])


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
