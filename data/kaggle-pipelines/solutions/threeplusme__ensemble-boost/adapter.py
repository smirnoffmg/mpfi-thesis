"""CES adapter: Kaggle kernel threeplusme/ensemble-boost (E70, 06.11.2026).

flavours-of-physics: whether a tau decay candidate is signal. The script's last
submission re-expressed as a scikit-learn Pipeline; the script is not executed. Line
numbers are those of original/ensemble-boost.py.

  features — the author's add_features (lines 38–48): flight distance significance,
             IP·dira, flight distance over the sum of the three momenta, lifetime times
             the mean track IP and the largest track chi2/dof, row by row; then every
             column but the author's filter_out list (lines 54, 57).
  model    — the blend of test4.csv (lines 224–245): 0.6 × UGradientBoostingClassifier
             (hep_ml; BinFlatnessLossFunction flat in mass for background, 15 bins; 500
             trees, depth 6, learning rate 0.15, subsample 0.7, random_state 369 + s;
             lines 76–82) + 0.4 × xgb.train (binary:logistic, eta 0.09, depth 8, gamma
             0.009, min_child_weight 5, subsample 0.7, colsample_bytree 0.7, seed 1 + s,
             1000 rounds; lines 101–127). The flatness loss reads `mass`, a column of the
             training table only: the model sees it on training rows only, never as a
             feature (train_features = the author's features), so the frame carries it
             back from training.csv (02.11 c, 05.11 w).

Seeds: the author fixed UGB at 369 and xgboost at 1; the run's seed s is added to both,
so seed 0 is the author's run.

Not carried over: the random forest rf1 (lines 69–72) — fitted, but the script's rf1pred
(line 226) is the UGB's prediction again, so the forest never reaches a submission; the
agreement, correlation and AUC prints on check_agreement.csv, check_correlation.csv and
training rows with min_ANNmuon > 0.4 (lines 130–221); the submissions test1–test3 written
before test4 (21.10/1: the last one).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).

Data: the competition's training frame as check-data built it (E65) plus `mass` from
training.csv by id, cached as <data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from hep_ml.gradientboosting import UGradientBoostingClassifier
from hep_ml.losses import BinFlatnessLossFunction
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "threeplusme/ensemble-boost"
COMPETITION = "flavours-of-physics"
TASK = "binary"
TARGET = "signal"
METRIC = "roc_auc"
MSS_COLUMNS = ("IPSig", "IP", "dira")  # 20.10/4
# The two boosters are built inside the blend's fit; mpfi moves these by name (PPS).
MODEL_PARAMS = ("ugb_max_depth", "xgb_max_depth")
SPLIT_SEED = kaggle.SPLIT_SEED
FLAT = "mass"

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

FILTER_OUT = ['id', 'min_ANNmuon', 'production', 'mass', 'signal', 'SPDhits', 'p0_track_Chi2Dof',
              'CDF1', 'CDF2', 'CDF3', 'isolationb', 'isolationc', 'p0_pt', 'p1_pt', 'p2_pt', 'p0_p',
              'p1_p', 'p2_p', 'p0_eta', 'p1_eta', 'p2_eta', 'DOCAone', 'DOCAtwo', 'DOCAthree']
XGB_PARAMS = {"objective": "binary:logistic", "learning_rate": 0.09, 'gamma': 0.009,
              "min_child_weight": 5, "silent": 1, "subsample": 0.7, "colsample_bytree": 0.7}
NUM_TREES = 1000


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['flight_dist_sig'] = df['FlightDistance'] / df['FlightDistanceError']
    df['NEW_IP_dira'] = df['IP'] * df['dira']
    df['NEW_FD_SUMP'] = df['FlightDistance'] / (df['p0_p'] + df['p1_p'] + df['p2_p'])
    df['NEW5_lt'] = df['LifeTime'] * (df['p0_IP'] + df['p1_IP'] + df['p2_IP']) / 3
    df['p_track_Chi2Dof_MAX'] = df.loc[:, ['p0_track_Chi2Dof', 'p1_track_Chi2Dof', 'p2_track_Chi2Dof']].max(axis=1)
    return df


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Lines 38–57: the new columns, then the author's features plus mass where it exists."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = add_features(X)
        features = [f for f in df.columns if f not in FILTER_OUT]
        return df[features + ([FLAT] if FLAT in df.columns else [])]


class UgbXgbBlend(ClassifierMixin, BaseEstimator):
    """Lines 76–82, 101–127, 224–243: 0.6 × flat-in-mass UGB + 0.4 × xgboost."""

    def __init__(self, ugb_max_depth: int = 6, xgb_max_depth: int = 8, random_state: int = 0) -> None:
        self.ugb_max_depth = ugb_max_depth
        self.xgb_max_depth = xgb_max_depth
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "UgbXgbBlend":
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.features_ = [c for c in X.columns if c != FLAT]
        loss = BinFlatnessLossFunction([FLAT], n_bins=15, uniform_label=0)
        self.ugb_ = UGradientBoostingClassifier(
            loss=loss, n_estimators=500, max_depth=self.ugb_max_depth, learning_rate=0.15,
            train_features=self.features_, subsample=0.7, random_state=369 + self.random_state)
        self.ugb_.fit(X[self.features_ + [FLAT]], y)
        params = {**XGB_PARAMS, "max_depth": self.xgb_max_depth, 'nthread': N_JOBS,
                  "seed": 1 + self.random_state}
        self.gbm_ = xgb.train(params, xgb.DMatrix(X[self.features_], y), NUM_TREES)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        rfpred = self.ugb_.predict_proba(X[self.features_])[:, 1]
        gbmpred = self.gbm_.predict(xgb.DMatrix(X[self.features_]))
        positive = 0.6 * rfpred + 0.4 * gbmpred
        return np.column_stack([1 - positive, positive])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    folder = Path(kaggle.frame_cli.DATA_DIR) / COMPETITION / "data"
    raw = pd.read_csv(folder / "training.csv.zip", usecols=["id", FLAT])
    frame = frame.merge(raw, on="id", how="left", validate="one_to_one")
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", UgbXgbBlend())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    probabilities = pipeline.predict_proba(features.loc[test].drop(columns=[FLAT]))[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
