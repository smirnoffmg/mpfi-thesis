"""CES adapter: Kaggle kernel fedoreme69/xgboost-lr (E70, 04.11.2026).

santander-customer-satisfaction: whether a customer is unsatisfied. The kernel's script
re-expressed as a scikit-learn Pipeline; the script itself is not executed. Line numbers
are those of original/xgboost-lr.py.

  fill     — missing values set to -1 (l. 51–52).
  constant — a column with zero standard deviation on the training rows is dropped
             (l. 55–61).
  dedup    — a column equal (`np.array_equal`) to an earlier one on the training rows is
             dropped (l. 66–75).
  gbdt     — XGBClassifier, 500 trees, defaults otherwise (author's seed 1580), fitted on
             every remaining column but ID (`train.columns[1:-1]`, l. 81, 112–113); its text
             dump is read back (l. 114, 119–127) and every distinct split `feature<value`
             becomes a binary column `1 if x < value else 0` (l. 130–134); the original
             columns are dropped (l. 137–138).
  model    — the average of L1 logistic regressions (C 0.25, author's seed 1580) over
             undersampled folds (l. 143–185): the rows of the minority class and of the
             majority class are each cut into int(n_majority / n_minority / 4) unshuffled
             StratifiedKFold folds (6 on our training part); model i is fitted on the
             minority rows outside fold i followed by the majority rows of fold i, and the
             score is the mean of the models' probabilities of the positive class.

Kept as written: the fold random_state 1580 with shuffle=False, which never had an effect
(today's StratifiedKFold refuses it, so it is not passed); the label encoder of l. 79–90
never fires, the frame has no text column (it would also fail: `preprocessing` is not
imported). The author iterates over a Python set of split strings (l. 120, 130), so his
column order changes with the process's hash seed; the order is fixed as the sorted split
strings (01.11 a), here and in both patches files of the original, so a repeat with the
same seed is identical and the original replays.

Not carried over: the commented-out GBDT on a 10-fold sample (l. 96–110), the averaged
training-row predictions and their AUC (l. 177, 184, 200, print only), the coefficient
file (l. 187–198), timing prints and file listing.

Hand-typed by the author (04.11 j), chosen outside the script: 500 trees, C 0.25, the
1:4 undersampling ratio and the fold seed 1580; the header (l. 3) reports leaderboard
0.822072 for this whole-train variant.

Library drift (20.10/7): the defaults are today's — xgboost builds depth-6 `hist` trees
with eta 0.3 (the scikit-learn wrapper of the author's 2016 xgboost defaulted to depth 3,
eta 0.1 and exact trees; from its documentation, not run), so the dump has more distinct
splits than the author's (2563 on our training part); LogisticRegression no longer
defaults to liblinear, the solver L1 had before scikit-learn 0.22, so liblinear is named,
and L1 is set as l1_ratio=1 (`penalty` is deprecated since 1.8; same coefficients). With
subsample and colsample 1 the xgboost seed changes nothing (xgboost's own default seed 0
is replaced by the run seed, as the author's 1580 is); liblinear's coordinate order
depends on the seed.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5): the top
share of scores is positive.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "fedoreme69/xgboost-lr"
COMPETITION = "santander-customer-satisfaction"
TASK = "binary"
TARGET = "TARGET"
METRIC = "roc_auc"
MSS_COLUMNS = ("var15", "saldo_medio_var5_hace2", "saldo_medio_var5_ult1")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED
ID = "ID"

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


class FillNA(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: Any = None) -> "FillNA":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.fillna(-1)


class DropConstant(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: Any = None) -> "DropConstant":
        self.kept_ = [c for c in X.columns if X[c].std() != 0]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.kept_]


class DropDuplicates(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: Any = None) -> "DropDuplicates":
        columns = list(X.columns)
        dropped = set()
        for i in range(len(columns) - 1):
            v = X[columns[i]].to_numpy()
            for j in range(i + 1, len(columns)):
                if np.array_equal(v, X[columns[j]].to_numpy()):
                    dropped.add(columns[j])
        self.kept_ = [c for c in columns if c not in dropped]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.kept_]


def _splits(dump: list[str]) -> list[str]:
    """The author's parse of the tree dump (l. 119–127), sorted: his set order is hash-seeded."""
    found: set[str] = set()
    for tree in dump:
        for line in tree.splitlines():
            if '<' in line:
                line = line.split(':')[1].strip()
                info = re.match(r'\[(.*)?\]', line).group(0)  # type: ignore[union-attr]
                found.add(re.sub(r'\[|\]', '', info))
    return sorted(found)


class GBDTFeatures(BaseEstimator, TransformerMixin):
    """l. 112–138: one binary column per distinct split of the booster."""

    def __init__(self, estimator: Any = None) -> None:
        self.estimator = estimator

    def fit(self, X: pd.DataFrame, y: Any) -> "GBDTFeatures":
        origin = X.drop(columns=[ID])
        self.booster_ = clone(self.estimator).fit(origin, y)
        self.splits_ = _splits(self.booster_.get_booster().get_dump())
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        out = np.empty((len(X), len(self.splits_)), dtype=np.uint8)
        for k, info in enumerate(self.splits_):
            key = info.split("<")[0].strip()
            value = float(info.split("<")[1].strip())
            out[:, k] = X[key].to_numpy() < value
        return out


class UndersampledLR(ClassifierMixin, BaseEstimator):
    """l. 143–185: the mean of one model per undersampled fold."""

    def __init__(self, estimator: Any = None) -> None:
        self.estimator = estimator

    def fit(self, X: np.ndarray, y: Any) -> "UndersampledLR":
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        minority, majority = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        if len(majority) < len(minority):
            minority, majority = majority, minority
        folds = int(len(majority) / len(minority) / 4.)
        skf1 = list(StratifiedKFold(folds, shuffle=False).split(minority, y[minority]))
        skf2 = StratifiedKFold(folds, shuffle=False).split(majority, y[majority])
        self.models_ = []
        for i, (_, neg_index) in enumerate(skf2):
            rows = np.concatenate([minority[skf1[i][0]], majority[neg_index]])
            self.models_.append(clone(self.estimator).fit(X[rows], y[rows]))
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        positive = np.average(np.array([m.predict_proba(X)[:, 1] for m in self.models_]), axis=0)
        return np.column_stack([1 - positive, positive])

    def predict(self, X: np.ndarray) -> np.ndarray:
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
    booster = XGBClassifier(n_estimators=500, random_state=1580, n_jobs=N_JOBS)
    linear = LogisticRegression(l1_ratio=1, C=0.25, solver="liblinear", random_state=1580)
    return Pipeline(
        [
            ("fill", FillNA()),
            ("constant", DropConstant()),
            ("dedup", DropDuplicates()),
            ("gbdt", GBDTFeatures(booster)),
            ("model", UndersampledLR(linear)),
        ]
    )


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    probabilities = pipeline.predict_proba(features.loc[test])[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    share = float(frame.loc[~test, TARGET].mean())
    labels = kaggle.labels_at_share(probabilities, share)
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
