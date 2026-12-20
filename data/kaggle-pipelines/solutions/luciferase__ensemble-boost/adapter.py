"""CES adapter: Kaggle kernel luciferase/ensemble-boost (E70/E71, 05.11.2026).

flavours-of-physics: whether a decay is the signal tau -> 3 mu. The script's XGBoost model
re-expressed as a scikit-learn Pipeline; the script is not executed. Line numbers are those
of original/ensemble-boost.py.

  features — the author's add_features (lines 38–45, applied at 47–48): flight distance over its error,
             IP·dira, flight distance over the sum of the three momenta, lifetime times the
             mean IP of the tracks, the largest track chi2/dof; then the columns of
             filter_out dropped (lines 54–57), all other columns kept in table order.
  model    — xgb.train with binary:logistic, learning_rate 0.1, max_depth 8, gamma 0.01,
             min_child_weight 5, subsample 0.7, colsample_bytree 0.7, silent 1, nthread 4,
             600 rounds (lines 101–112, 127); the author's seed 1 is replaced by the run seed.
             Its test prediction is the submission xgboost_submission.csv (lines 225, 232–235).

The script writes two submissions and names neither as chosen: xgboost_submission.csv
(XGBoost, lines 232–235) and, after it, ub_xgboost_submission.csv (hep_ml
UGradientBoostingClassifier with a flatness loss on mass, lines 237–240). By 21.10/1 the
last submission of a model on a library of the protocol (sklearn, xgboost, lightgbm,
catboost) is carried over: the XGBoost one; hep_ml is outside the list.

Not carried over, with the reason: the random forest rf1 (lines 67–71) and the
UGradientBoostingClassifier (lines 75–82), which feed no carried-over submission; the
agreement (KS) checks on check_agreement.csv, the truncated AUC on training rows with
min_ANNmuon > 0.4 (lines 59, 160–220) — printing only; the commented-out blends, grid
search and the third submission (commented lines 84–158, 186–208, 228–230, 244–245). mass, production and
min_ANNmuon exist only in the Kaggle training table and are not in the frame (12.10/12);
the author drops them from the features (line 54).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric ROC AUC,
predictions are labels at the training part's class share (20.10/5).
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "luciferase/ensemble-boost"
COMPETITION = "flavours-of-physics"
TASK = "binary"
TARGET = "signal"
METRIC = "roc_auc"
MSS_COLUMNS = ("IPSig", "IP", "dira")  # 20.10/4
# The booster's settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "min_child_weight")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

FILTER_OUT = ['id', 'min_ANNmuon', 'production', 'mass', 'signal', 'SPDhits', 'p0_track_Chi2Dof',
              'CDF1', 'CDF2', 'CDF3', 'isolationb', 'isolationc', 'p0_pt', 'p1_pt', 'p2_pt', 'p0_p',
              'p1_p', 'p2_p', 'p0_eta', 'p1_eta', 'p2_eta', 'DOCAone', 'DOCAtwo', 'DOCAthree']
PARAMS = {"objective": "binary:logistic", "learning_rate": 0.1, "gamma": 0.01, "subsample": 0.7,
          "colsample_bytree": 0.7, "silent": 1}
NUM_TREES = 600


def _add_features(df: pd.DataFrame) -> pd.DataFrame:
    df['flight_dist_sig'] = df['FlightDistance'] / df['FlightDistanceError']
    df['NEW_IP_dira'] = df['IP'] * df['dira']
    df['NEW_FD_SUMP'] = df['FlightDistance'] / (df['p0_p'] + df['p1_p'] + df['p2_p'])
    df['NEW5_lt'] = df['LifeTime'] * (df['p0_IP'] + df['p1_IP'] + df['p2_IP']) / 3
    df['p_track_Chi2Dof_MAX'] = df.loc[:, ['p0_track_Chi2Dof', 'p1_track_Chi2Dof', 'p2_track_Chi2Dof']].max(axis=1)
    return df


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Lines 37–57: five new columns, then the columns of filter_out dropped."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = _add_features(X.copy())
        return df[[f for f in df.columns if f not in FILTER_OUT]]


class AuthorXGB(ClassifierMixin, BaseEstimator):
    """Lines 102–115: xgb.train for 600 rounds, no early stopping."""

    def __init__(self, max_depth: int = 8, min_child_weight: int = 5, random_state: int = 1) -> None:
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "AuthorXGB":
        self.classes_ = np.unique(y)
        params = {**PARAMS, "max_depth": self.max_depth, "min_child_weight": self.min_child_weight,
                  "nthread": N_JOBS, "seed": self.random_state}
        self.booster_ = xgb.train(params, xgb.DMatrix(X, np.asarray(y)), NUM_TREES)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        positive = self.booster_.predict(xgb.DMatrix(X))
        return np.column_stack([1 - positive, positive])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", AuthorXGB())])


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
