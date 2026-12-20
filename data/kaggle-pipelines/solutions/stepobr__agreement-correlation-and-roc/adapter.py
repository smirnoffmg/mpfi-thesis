"""CES adapter: Kaggle kernel stepobr/agreement-correlation-and-roc (E70, 03.11.2026).

flavours-of-physics: whether a decay is the signal τ → μμμ. The script blends a
uBoost-style gradient boosting of hep_ml with XGBoost; re-expressed as a scikit-learn
Pipeline, the script is not executed. Line numbers are those of
agreement-correlation-and-roc.py.

  features — add_features (lines 37–47): flight_dist_sig, NEW_FD_SUMP, NEW5_lt,
             p_track_Chi2Dof_MAX; then every column but those of filter_out (id,
             min_ANNmuon, production, mass, signal, SPDhits, p0_track_Chi2Dof, CDF1–3,
             isolationb, isolationc, p*_pt, p*_p, p*_eta, DOCAone–three), in the order of
             the table, new columns last (lines 57–60). `mass` passes through for the
             loss of the first model only.
  model    — the submission (line 157): 0.4 · UGradientBoostingClassifier
             + 0.4 · XGBoost + 0.2 · UGradientBoostingClassifier again, that is
             0.6 · uGB + 0.4 · XGBoost, probabilities blended. The author's diagnostics
             (lines 116, 127, 134) put the random forest rf1 in the 0.2 slot, but the
             submission line names `rf` twice; the submission is carried over as
             written (an author's error kept, as in E70 for scirpus/python-xgb-lb-41047).
             UGradientBoostingClassifier (hep_ml): BinFlatnessLossFunction(['mass'],
             n_bins=15, uniform_label=0), 200 trees, max_depth 6, learning_rate 0.15,
             subsample 0.7, random_state 369, trees on the author's features, fitted on
             them plus mass (lines 76–82).
             xgb.train (binary:logistic, eta 0.2, max_depth 4, min_child_weight 1,
             subsample 0.7, colsample_bytree 0.7, seed 1), 500 rounds (lines 88–113).
             Model seed s moves both seeds: 369 + s and 1 + s, so seed 0 is the author's.

mass is a column of the training table only; the competition's frame drops it from the
features (12.10/12), and the author does as well: it is not a feature and is not needed
to predict, only the flatness loss reads it on the training rows (uniformity of the
background's score in mass, the organisers' correlation check). Like a fit weight from
a training-only column (02.11 (c)), no holdout label reaches the model. It is joined back
to the frame by id from training.csv and is never a column of either model's trees.

Not carried over: the random forest rf1 (500 trees, entropy, max_depth 10; lines 70–73),
which is fitted but reaches only the diagnostics, not the submission; the KS and CvM
checks on check_agreement and check_correlation and the truncated AUC on the training
rows with min_ANNmuon > 0.4 (lines 32–33, 49–50, 62, 115–154: diagnostics on the
organisers' check tables and evaluation.py, nothing of them reaches the model); the file
of the submission (lines 158–159). `silent` is logging (xgboost 3 has `verbosity`),
threads come from CES_N_JOBS; xgboost 3 builds trees by `hist`, the author's by
`exact` — version drift (20.10/7).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).

Data: the competition's training frame as check-data built it (E65) plus `mass`,
cached as <data_dir>/frame.parquet on first load.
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

NAME = "stepobr/agreement-correlation-and-roc"
COMPETITION = "flavours-of-physics"
TASK = "binary"
TARGET = "signal"
METRIC = "roc_auc"
MSS_COLUMNS = ("IPSig", "IP", "dira")  # 20.10/4
# Both boosters are built in fit; their settings are moved by name (PPS).
MODEL_PARAMS = ("ub_learning_rate", "xgb_min_child_weight")
SPLIT_SEED = kaggle.SPLIT_SEED
UNIFORM = "mass"

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
FILTER_OUT = ['id', 'min_ANNmuon', 'production', 'mass', 'signal', 'SPDhits', 'p0_track_Chi2Dof',
              'CDF1', 'CDF2', 'CDF3', 'isolationb', 'isolationc', 'p0_pt', 'p1_pt', 'p2_pt',
              'p0_p', 'p1_p', 'p2_p', 'p0_eta', 'p1_eta', 'p2_eta', 'DOCAone', 'DOCAtwo',
              'DOCAthree']


def _add_features(df: pd.DataFrame) -> pd.DataFrame:
    df['flight_dist_sig'] = df['FlightDistance'] / df['FlightDistanceError']
    df['NEW_FD_SUMP'] = df['FlightDistance'] / (df['p0_p'] + df['p1_p'] + df['p2_p'])
    df['NEW5_lt'] = df['LifeTime'] * (df['p0_IP'] + df['p1_IP'] + df['p2_IP']) / 3
    df['p_track_Chi2Dof_MAX'] = df.loc[:, ['p0_track_Chi2Dof', 'p1_track_Chi2Dof', 'p2_track_Chi2Dof']].max(axis=1)
    return df


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Lines 37–60: the four new columns, the author's selection, mass kept for the loss."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = _add_features(X.copy())
        features = [f for f in df.columns if f not in FILTER_OUT]
        return df[features + ([UNIFORM] if UNIFORM in df.columns else [])]


class UBoostXGBBlend(ClassifierMixin, BaseEstimator):
    """Lines 76–113, 157: 0.4 · uGB + 0.4 · XGBoost + 0.2 · uGB."""

    def __init__(self, ub_n_estimators: int = 200, ub_max_depth: int = 6,
                 ub_learning_rate: float = 0.15, ub_subsample: float = 0.7, n_bins: int = 15,
                 xgb_rounds: int = 500, xgb_learning_rate: float = 0.2, xgb_max_depth: int = 4,
                 xgb_min_child_weight: float = 1, xgb_subsample: float = 0.7,
                 xgb_colsample_bytree: float = 0.7, random_state: int = 0) -> None:
        self.ub_n_estimators = ub_n_estimators
        self.ub_max_depth = ub_max_depth
        self.ub_learning_rate = ub_learning_rate
        self.ub_subsample = ub_subsample
        self.n_bins = n_bins
        self.xgb_rounds = xgb_rounds
        self.xgb_learning_rate = xgb_learning_rate
        self.xgb_max_depth = xgb_max_depth
        self.xgb_min_child_weight = xgb_min_child_weight
        self.xgb_subsample = xgb_subsample
        self.xgb_colsample_bytree = xgb_colsample_bytree
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "UBoostXGBBlend":
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.features_ = [c for c in X.columns if c != UNIFORM]
        loss = BinFlatnessLossFunction([UNIFORM], n_bins=self.n_bins, uniform_label=0)
        self.ub_ = UGradientBoostingClassifier(
            loss=loss, n_estimators=self.ub_n_estimators, max_depth=self.ub_max_depth,
            learning_rate=self.ub_learning_rate, train_features=self.features_,
            subsample=self.ub_subsample, random_state=369 + self.random_state)
        self.ub_.fit(X[self.features_ + [UNIFORM]], y)
        params = {"objective": "binary:logistic", "learning_rate": self.xgb_learning_rate,
                  "max_depth": self.xgb_max_depth, "min_child_weight": self.xgb_min_child_weight,
                  "subsample": self.xgb_subsample, "colsample_bytree": self.xgb_colsample_bytree,
                  "nthread": N_JOBS, "seed": 1 + self.random_state}
        self.gbm_ = xgb.train(params, xgb.DMatrix(X[self.features_], y), self.xgb_rounds)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        ub = self.ub_.predict_proba(X[self.features_])[:, 1]
        gbm = self.gbm_.predict(xgb.DMatrix(X[self.features_]))
        positive = 0.4 * ub + 0.4 * gbm + 0.2 * ub
        return np.column_stack([1 - positive, positive])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    raw = Path(kaggle.frame_cli.DATA_DIR) / COMPETITION / "data" / "training.csv.zip"
    mass = pd.read_csv(raw, usecols=["id", UNIFORM]).set_index("id")[UNIFORM]
    frame[UNIFORM] = frame["id"].map(mass)
    if frame[UNIFORM].isna().any():
        raise ValueError("mass missing for some ids")
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", UBoostXGBBlend())])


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
