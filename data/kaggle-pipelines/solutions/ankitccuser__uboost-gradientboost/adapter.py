"""CES adapter: Kaggle kernel ankitccuser/uboost-gradientboost (E70, 05.11.2026).

flavours-of-physics: whether a decay is the signal τ → μμμ. The script's blend
re-expressed as a scikit-learn Pipeline; the script is not executed. Line numbers are
those of original/uboost-gradientboost.py.

  select  — the author's 34 columns (lines 19–28): every feature except SPDhits ("makes
            the agreement check fail", line 18); id is not among them.
  model   — the training rows shuffled by numpy's global generator (line 14,
            np.random.permutation, unseeded by the author: 01.11 (a), here the model
            seed), then the mean of two boosters (lines 33–43):
            hep_ml UGradientBoostingClassifier (LogLossFunction, 100 trees, lr 0.245,
            subsample 0.7, random_state 3) and scikit-learn GradientBoostingClassifier
            (120 trees, lr 0.256, subsample 0.7, max_features 34, random_state 3);
            0.5·P_ub + 0.5·P_gb of the signal class, in the author's order of terms.

Shuffling changes which rows the subsamples of both boosters draw, so it is part of the
model, not of the evaluation. Not carried over: the prints and the submission file
(line 49). The Kaggle agreement and correlation checks were scored by the organisers,
not in the script.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).

Data: the competition's training frame as check-data built it (E65, mass, production
and min_ANNmuon removed as training-only, 12.10/12), cached as <data_dir>/frame.parquet.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from hep_ml.gradientboosting import LogLossFunction, UGradientBoostingClassifier
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "ankitccuser/uboost-gradientboost"
COMPETITION = "flavours-of-physics"
TASK = "binary"
TARGET = "signal"
METRIC = "roc_auc"
MSS_COLUMNS = ("IPSig", "IP", "dira")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

FEATURES = ['LifeTime', 'dira', 'FlightDistance', 'FlightDistanceError', 'IP',
            'IPSig', 'VertexChi2', 'pt', 'DOCAone', 'DOCAtwo', 'DOCAthree',
            'IP_p0p2', 'IP_p1p2', 'isolationa', 'isolationb', 'isolationc',
            'isolationd', 'isolatione', 'isolationf', 'iso', 'CDF1', 'CDF2',
            'p0_track_Chi2Dof', 'p1_track_Chi2Dof', 'p2_track_Chi2Dof', 'p0_IP',
            'p1_IP', 'p2_IP', 'p0_IPSig', 'p1_IPSig', 'p2_IPSig',
            'p0_eta', 'p1_eta', 'p2_eta']


class Select(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: Any = None) -> "Select":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[FEATURES]


class ShuffledBlend(ClassifierMixin, BaseEstimator):
    """Lines 14 and 33–43: both boosters fitted on the shuffled rows, probabilities averaged."""

    def __init__(self, ub: Any = None, gb: Any = None, random_state: int = 0) -> None:
        self.ub = ub
        self.gb = gb
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "ShuffledBlend":
        y = pd.Series(np.asarray(y), index=X.index)
        order = np.random.RandomState(self.random_state).permutation(len(X))
        X, y = X.iloc[order], y.iloc[order]
        self.classes_ = np.unique(y)
        self.ub_ = clone(self.ub).fit(X, y)
        self.gb_ = clone(self.gb).fit(X, y)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        positive = 0.5 * self.ub_.predict_proba(X)[:, 1] + 0.5 * self.gb_.predict_proba(X)[:, 1]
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
    ub = UGradientBoostingClassifier(loss=LogLossFunction(), n_estimators=100, random_state=3,
                                     learning_rate=0.245, subsample=0.7)
    gb = GradientBoostingClassifier(n_estimators=120, random_state=3, learning_rate=0.256,
                                    subsample=0.7, max_features=34)
    return Pipeline([("select", Select()), ("model", ShuffledBlend(ub, gb))])


def scores(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> np.ndarray:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    return pipeline.predict_proba(features.loc[test])[:, 1]


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    probabilities = scores(pipeline, frame, model_seed, split_seed)
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
