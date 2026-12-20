"""CES adapter: Kaggle kernel harshaneel/check-you-agreement-correlation-and-roc (E70, 06.11.2026).

flavours-of-physics: whether a tau decay event is the signal tau -> 3 mu. Ben Hamner's
RF + XGBoost example script with the author's agreement, correlation and AUC printouts
added (script lines 1-12 say so); the model re-expressed as a scikit-learn Pipeline, the
script is not executed. Line numbers are those of check-you-agreement-correlation-and-roc.py.

  features — train.columns[1:-5] (line 30): every column of training.csv between id and
             SPDhits, i.e. without id, SPDhits and the four last columns (production, signal,
             mass, min_ANNmuon); the frame lacks production, mass and min_ANNmuon (12.10/12),
             so the same 45 columns are named here.
  model    — the mean of two probabilities (lines 71-72): RandomForestClassifier(500 trees,
             entropy, random_state 1; line 33) and xgb.train(binary:logistic, eta 0.003,
             max_depth 6, min_child_weight 9, subsample 0.7, colsample_bytree 0.7, seed 1,
             1000 rounds; lines 37-46), both fitted on all training rows (lines 34, 46).
             The run's seed goes to random_state and to the booster's seed (the author's 1).

Not carried over: the KS agreement check on check_agreement.csv (lines 48-56), the CvM
correlation check on check_correlation.csv (lines 58-62) and the truncated AUC on the
training rows with min_ANNmuon > 0.4 (lines 27, 64-68): printouts only, nothing of them
reaches the submission; the submission file itself (lines 73-74).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric ROC AUC
(the competition's weighted truncated AUC needs the training-only columns), predictions are
labels at the training part's class share (20.10/5).
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "harshaneel/check-you-agreement-correlation-and-roc"
COMPETITION = "flavours-of-physics"
TASK = "binary"
TARGET = "signal"
METRIC = "roc_auc"
MSS_COLUMNS = ("IPSig", "IP", "dira")  # 20.10/4
# The forest's and booster's settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("n_estimators", "max_depth")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

FEATURES = [
    "LifeTime", "dira", "FlightDistance", "FlightDistanceError", "IP", "IPSig", "VertexChi2",
    "pt", "DOCAone", "DOCAtwo", "DOCAthree", "IP_p0p2", "IP_p1p2", "isolationa", "isolationb",
    "isolationc", "isolationd", "isolatione", "isolationf", "iso", "CDF1", "CDF2", "CDF3",
    "ISO_SumBDT", "p0_IsoBDT", "p1_IsoBDT", "p2_IsoBDT", "p0_track_Chi2Dof", "p1_track_Chi2Dof",
    "p2_track_Chi2Dof", "p0_IP", "p1_IP", "p2_IP", "p0_IPSig", "p1_IPSig", "p2_IPSig", "p0_pt",
    "p1_pt", "p2_pt", "p0_p", "p1_p", "p2_p", "p0_eta", "p1_eta", "p2_eta",
]
XGB_PARAMS = {"objective": "binary:logistic", "eta": 0.003, "max_depth": 6,
              "min_child_weight": 9, "subsample": 0.7, "colsample_bytree": 0.7}


class RfXgbAverage(ClassifierMixin, BaseEstimator):
    """Lines 33-46 and 71-72: a random forest and an XGBoost booster, probabilities averaged."""

    def __init__(self, n_estimators: int = 500, num_trees: int = 1000, max_depth: int = 6,
                 random_state: int = 1) -> None:
        self.n_estimators = n_estimators
        self.num_trees = num_trees
        self.max_depth = max_depth
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "RfXgbAverage":
        self.classes_ = np.unique(y)
        self.rf_ = RandomForestClassifier(n_estimators=self.n_estimators, n_jobs=N_JOBS,
                                          criterion="entropy", random_state=self.random_state)
        self.rf_.fit(X, y)
        params = {**XGB_PARAMS, "max_depth": self.max_depth, "seed": self.random_state,
                  "nthread": N_JOBS}
        self.gbm_ = xgb.train(params, xgb.DMatrix(X, np.asarray(y)), self.num_trees)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        positive = (self.rf_.predict_proba(X)[:, 1] + self.gbm_.predict(xgb.DMatrix(X))) / 2
        return np.column_stack([1 - positive, positive])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


class Select(BaseEstimator, TransformerMixin):
    """Line 30: the author's feature columns."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "Select":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[FEATURES]


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", Select()), ("model", RfXgbAverage())])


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
