"""CES adapter: Kaggle kernel josefslavicek/simplified-version-of-my-solution (E70, 05.11.2026).

flavours-of-physics: whether an event is the tau → 3 mu decay (signal). The author's
script re-expressed as a scikit-learn Pipeline; the script is not executed. Line numbers
are those of original/simplified-version-of-my-solution.py.

  features — the author's feature list (line 209, `columns[1:-5]` of the competition's
             training.csv: every column but id, SPDhits and the four last ones —
             production, signal, mass, min_ANNmuon), plus the four features of
             add_features (lines 190–195; flight_dist_sig, NEW_FD_SUMP, NEW5_lt,
             p_track_Chi2Dof_MAX, taken by the author from justfor's kernel).
  model    — the blend of lines 284–295: "strong" XGBoost (350 rounds) on the features in
             the author's PCA base (class PCA, lines 27–64: eigenvectors of the inverse
             covariance ordered by |eigenvalue|, scaled to unit variance; toXgbInput,
             lines 182–186) and "weak" XGBoost (13 rounds) on the raw features, both with
             xgbParams of lines 242–250 (binary:logistic, eta 0.3, depth 5,
             min_child_weight 3, lambda 1, subsample 0.7, colsample_bytree 0.7), fitted on
             the whole training part. The PCA is fitted on the training part without a
             random tenth of its rows (lines 204–206, 221), as the author does. The
             submitted score is q·strong^256 + (1 − q)·weak clipped to [0, 1], with q the
             last value of np.arange(0.1, 1.01, 0.1) — 1.0, the last file the loop of lines
             292–299 writes (21.10/1); the weak model is fitted and blended with weight
             1 − q = 0, as written.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
numpy 2.5 returns complex arrays from eig, so the eigenvectors are taken as real when no
eigenvalue is complex, as older numpy returned them (on our training part every imaginary
part is zero); xgboost ignores the author's `silent`.

Seeds: the author fixes xgboost's seed to 1 (line 250); here it is the run's model seed.
random.sample of line 204 is unseeded in the script (01.11 a): here random.Random(model
seed); the original's patches seed Python's random with 1 (author run) and 2 (noise run).

Not transferred: the models fitted on 90 % of the training rows and the loop of lines
256–281 that prints squared error, the weighted ROC, the agreement and correlation tests
on the tenth left out and on check_agreement.csv / check_correlation.csv for three
exponents — printed only, nothing reaches the submission (05.11 p); the other nine
submission files (q 0.1–0.9).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric ROC
AUC on the blended score, predictions are labels at the training part's class share
(20.10/5).

Data: the competition's training frame as check-data built it (E65; mass, production
and min_ANNmuon removed as training-only, 12.10/12), cached as <data_dir>/frame.parquet.
"""

import os
import random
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

NAME = "josefslavicek/simplified-version-of-my-solution"
COMPETITION = "flavours-of-physics"
TASK = "binary"
TARGET = "signal"
METRIC = "roc_auc"
MSS_COLUMNS = ("IPSig", "IP", "dira")  # 20.10/4
MODEL_PARAMS = ("max_depth", "eta")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

# Columns 1..45 of training.csv, i.e. `columns[1:-5]` of the author's layout (line 209).
FEATURES0 = [
    "LifeTime", "dira", "FlightDistance", "FlightDistanceError", "IP", "IPSig", "VertexChi2",
    "pt", "DOCAone", "DOCAtwo", "DOCAthree", "IP_p0p2", "IP_p1p2", "isolationa", "isolationb",
    "isolationc", "isolationd", "isolatione", "isolationf", "iso", "CDF1", "CDF2", "CDF3",
    "ISO_SumBDT", "p0_IsoBDT", "p1_IsoBDT", "p2_IsoBDT", "p0_track_Chi2Dof",
    "p1_track_Chi2Dof", "p2_track_Chi2Dof", "p0_IP", "p1_IP", "p2_IP", "p0_IPSig", "p1_IPSig",
    "p2_IPSig", "p0_pt", "p1_pt", "p2_pt", "p0_p", "p1_p", "p2_p", "p0_eta", "p1_eta", "p2_eta",
]
XGB_PARAMS = {"objective": "binary:logistic", "eta": 0.3, "max_depth": 5, "min_child_weight": 3,
              "silent": 1, "lambda": 1.0, "subsample": 0.7, "colsample_bytree": 0.7, "seed": 1}
N_TREES_STRONG = 350
N_TREES_WEAK = 13
EXPONENT = 256
Q = float(np.arange(0.1, 1.01, 0.1)[-1])


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df['flight_dist_sig'] = df['FlightDistance']/df['FlightDistanceError']
    df['NEW_FD_SUMP'] = df['FlightDistance']/(df['p0_p']+df['p1_p']+df['p2_p'])
    df['NEW5_lt'] = df['LifeTime']*(df['p0_IP']+df['p1_IP']+df['p2_IP'])/3
    df['p_track_Chi2Dof_MAX'] = df.loc[:, ['p0_track_Chi2Dof', 'p1_track_Chi2Dof', 'p2_track_Chi2Dof']].max(axis=1)
    return df


class AuthorPCA:
    """class PCA of lines 27–64, kept as written."""

    def __init__(self, x: np.ndarray) -> None:
        mu = np.mean(x, axis=1)
        mu = np.reshape(mu, (mu.size, 1))
        self.mu = mu.copy()
        sigma = np.cov(x, bias=1)
        w, v = np.linalg.eig(np.linalg.inv(sigma))
        # numpy 2.5 returns complex arrays from eig; older numpy returned real ones when no
        # eigenvalue was complex (20.10/7, the same patch as in the original).
        if np.all(w.imag == 0):
            w, v = w.real, v.real
        v = np.transpose((np.transpose(v))[(-np.abs(w)).argsort()]).copy()
        self.base = v.copy()
        ds = np.subtract(x, self.mu)
        sigma2 = np.cov(np.dot(np.transpose(self.base), ds), bias=1)
        sigmaDiag = np.diag(sigma2).copy()
        sigmaDiag[sigmaDiag < 1.0e-12] = 1.0e-12
        scaleFlat = np.sqrt(sigmaDiag) ** -1
        self.scale = np.multiply(np.eye(scaleFlat.size), np.transpose(scaleFlat)).copy()

    def toPCABase(self, xs: np.ndarray, dim: int) -> np.ndarray:
        ds = np.subtract(xs, self.mu)
        ds = np.dot(np.transpose(self.base[:, 0:dim]), ds)
        return np.dot(self.scale[0:dim, 0:dim], ds)


def _xgb_input(pca: AuthorPCA, df: pd.DataFrame) -> pd.DataFrame:
    x = np.transpose(df.values)
    x = pca.toPCABase(x, x.shape[0])
    return pd.DataFrame(np.transpose(x).copy())


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Lines 209–218: the author's columns and add_features."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return add_features(X[FEATURES0].reset_index(drop=True).copy())


class StrongWeakBlend(ClassifierMixin, BaseEstimator):
    """Lines 204–206, 221, 229–236, 284–295: PCA on 90 % of the rows, two boosters, the blend."""

    def __init__(self, max_depth: int = 5, eta: float = 0.3, random_state: int = 1) -> None:
        self.max_depth = max_depth
        self.eta = eta
        self.random_state = random_state

    def _params(self) -> dict[str, Any]:
        return {**XGB_PARAMS, "max_depth": self.max_depth, "eta": self.eta,
                "seed": self.random_state, "nthread": N_JOBS}

    def fit(self, X: pd.DataFrame, y: Any) -> "StrongWeakBlend":
        X = X.reset_index(drop=True)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        rows10 = random.Random(self.random_state).sample(list(X.index), int(X.shape[0] / 10))
        self.pca_ = AuthorPCA(np.transpose(X.drop(rows10).values))
        params = self._params()
        self.strong_ = xgb.train(params, xgb.DMatrix(_xgb_input(self.pca_, X), y), N_TREES_STRONG)
        self.weak_ = xgb.train(params, xgb.DMatrix(X, y), N_TREES_WEAK)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        X = X.reset_index(drop=True)
        strong = self.strong_.predict(xgb.DMatrix(_xgb_input(self.pca_, X)))
        weak = self.weak_.predict(xgb.DMatrix(X))
        p = Q * (strong ** EXPONENT) + (1 - Q) * weak
        p[p < 0] = 0
        p[p > 1] = 1
        return np.column_stack([1 - p, p])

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
    return Pipeline([("features", AuthorFeatures()), ("model", StrongWeakBlend())])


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
