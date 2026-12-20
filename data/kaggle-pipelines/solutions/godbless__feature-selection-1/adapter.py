"""CES adapter: Kaggle kernel godbless/feature-selection-1 (E70, 02.11.2026).

santander-customer-satisfaction: whether a customer is unsatisfied. The author's script
(feature-selection-1.py, kernel title "xgb_classifier") re-expressed as a scikit-learn
Pipeline; the script itself is not executed. Line numbers are those of the .py.

  constant — a column with standard deviation 0 is dropped (lines 19–26), fitted on the
             training rows.
  dedup    — a column equal to an earlier one (`np.array_equal`) is dropped (lines 28–38).
  pca      — ID is dropped (line 44); three principal components of the remaining
             columns, each column first scaled to unit L2 norm over the rows it is given
             (`normalize(..., axis=0)`), are inserted at position 1 in the order PCAThree,
             PCATwo, PCAOne (lines 46–62). The author normalizes the test table by its own
             column norms (line 52): kept — at predict time the rows passed in are
             normalized on their own, at fit time the training rows, as in the script.
  select   — SelectFromModel at the default threshold (mean importance) over an
             ExtraTreesClassifier (random_state 1729, bootstrap, balanced class weights,
             defaults otherwise) fitted on the rows scaled to unit L2 norm
             (`normalize(X)`, axis 1), while the selection is applied to the unscaled
             columns (lines 68–74); the model sees the selected columns as a bare array.
  model    — CalibratedClassifierCV, isotonic, cv 10, over an XGBClassifier (350 trees,
             depth 6, learning rate 0.025, subsample 0.95, colsample_bytree 0.85,
             seed 4242; lines 84–88); the score is the calibrated probability of the
             positive class (line 92).

Not carried over: the prints of the explained variance and shapes (lines 53, 76), the
commented-out XGBClassifier (lines 82–83), the submission file (line 95). The script has
no validation of its own and prints no metric.

Library drift (20.10/7): the defaults are today's — the forest has 100 trees (10 before
scikit-learn 0.22), xgboost builds `hist` trees; PCA's `auto` solver picks the exact
covariance solver on this shape, so it has no random step. The run's model seed reaches
the forest and xgboost as an offset from the author's seeds (forest 1729 + seed, xgboost
4242 + seed), so model seed 0 is the author's run; the calibration folds are
StratifiedKFold without shuffle.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import normalize
from xgboost import XGBClassifier

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "godbless/feature-selection-1"
COMPETITION = "santander-customer-satisfaction"
TASK = "binary"
TARGET = "TARGET"
METRIC = "roc_auc"
MSS_COLUMNS = ("var15", "saldo_medio_var5_hace2", "saldo_medio_var5_ult1")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED
KEY = "ID"

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
# The author seeds the forest and xgboost apart; model seed 0 is his run (lines 68, 86).
AUTHOR_SEEDS = {"select__estimator__random_state": 1729, "model__estimator__random_state": 4242}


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


class InsertPCA(BaseEstimator, TransformerMixin):
    """Lines 44–62: ID dropped, three components of the column-normalized rows inserted at 1."""

    def __init__(self, n_components: int = 3) -> None:
        self.n_components = n_components

    def fit(self, X: pd.DataFrame, y: Any = None) -> "InsertPCA":
        features = X.drop(columns=[KEY], errors="ignore")
        self.pca_ = PCA(n_components=self.n_components).fit(normalize(features, axis=0))
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.drop(columns=[KEY], errors="ignore").copy()
        projected = self.pca_.transform(normalize(out, axis=0))
        for i, name in enumerate(("PCAOne", "PCATwo", "PCAThree")[: self.n_components]):
            out.insert(1, name, projected[:, i])
        return out


class NormalizedForestSelect(BaseEstimator, TransformerMixin):
    """Lines 68–74: the forest is fitted on row-normalized data, the selection cuts raw columns."""

    def __init__(self, estimator: Any = None) -> None:
        self.estimator = estimator

    def fit(self, X: pd.DataFrame, y: Any) -> "NormalizedForestSelect":
        forest = clone(self.estimator).fit(normalize(X), y)
        self.selector_ = SelectFromModel(forest, prefit=True)
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        return self.selector_.transform(np.asarray(X))


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    forest = ExtraTreesClassifier(random_state=1729, bootstrap=True, class_weight="balanced",
                                  n_jobs=N_JOBS)
    booster = XGBClassifier(missing=np.nan, max_depth=6, n_estimators=350, learning_rate=0.025,
                            subsample=0.95, colsample_bytree=0.85, random_state=4242,
                            n_jobs=N_JOBS)
    return Pipeline(
        [
            ("constant", DropConstant()),
            ("dedup", DropDuplicates()),
            ("pca", InsertPCA()),
            ("select", NormalizedForestSelect(forest)),
            ("model", CalibratedClassifierCV(booster, method="isotonic", cv=10)),
        ]
    )


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {
        k: AUTHOR_SEEDS.get(k, 0) + model_seed
        for k in pipeline.get_params()
        if k.endswith("random_state")
    }
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    probabilities = pipeline.predict_proba(features.loc[test])[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    share = float(frame.loc[~test, TARGET].mean())
    labels = kaggle.labels_at_share(probabilities, share)
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
