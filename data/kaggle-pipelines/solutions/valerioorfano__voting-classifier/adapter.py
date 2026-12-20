"""CES adapter: Kaggle kernel valerioorfano/voting-classifier (E70, 01.11.2026).

santander-customer-satisfaction: whether a customer is unsatisfied. The kernel's script
re-expressed as a scikit-learn Pipeline; the script itself is not executed. Line numbers
are those of voting-classifier.py.

  constant — a column with zero standard deviation on the training rows is dropped
             (l. 17–24).
  dedup    — a column equal (`np.array_equal`) to an earlier one is dropped, in the
             author's loop order (l. 26–36).
  drop_id  — ID is not a feature (`train.drop(["TARGET","ID"])`, l. 39–43).
  model    — the soft vote, equal weights, of AdaBoostClassifier (500 rounds),
             ExtraTreesClassifier (500 trees, gini, depth 5), XGBClassifier (500 trees,
             depth 5, seed 1729, defaults otherwise) and GradientBoostingClassifier
             (500 rounds) (l. 63–69), fitted, as the author fits it, on 80 % of the rows it
             is given: `train_test_split(test_size=0.20, random_state=1729)` (l. 45); the
             other 20 % serve only the author's printed AUC (l. 71–72). The split keeps
             the author's fixed seed 1729 (`split_state`, not a model seed), as the
             early-stopping split of the E70 home-credit adapter kept its seed 18. The
             score is the vote's probability of the positive class (l. 75).

Seeds (user decision 01.11 (a)): AdaBoost, ExtraTrees and GradientBoosting have no seed
in the author's script; here they take the run's model seed, like the xgboost seed.

Not carried over: the commented-out SelectFromModel block (l. 48–59, inside a string
literal, never runs), the shape and AUC printouts, confusion_matrix (imported, unused),
the submission file (l. 76–79) — the vote's scores on the holdout are the predictions.

Library drift (20.10/7): the defaults are today's — AdaBoost runs SAMME (SAMME.R, the
default of the author's scikit-learn, is removed), xgboost builds `hist` trees with
learning rate 0.3; with subsample and colsample 1 the xgboost seed changes nothing.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5): the top
share of scores is positive.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    VotingClassifier,
)
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "valerioorfano/voting-classifier"
COMPETITION = "santander-customer-satisfaction"
TASK = "binary"
TARGET = "TARGET"
METRIC = "roc_auc"
MSS_COLUMNS = ("var15", "saldo_medio_var5_hace2", "saldo_medio_var5_ult1")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


class DropConstant(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: Any = None) -> "DropConstant":
        self.kept_ = list(X.columns[(X.std() != 0).to_numpy()])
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


class DropID(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: Any = None) -> "DropID":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.drop(columns=["ID"], errors="ignore")


class FitOnSplit(ClassifierMixin, BaseEstimator):
    """L. 45: the estimator learns from the larger part of a fixed split of its rows."""

    def __init__(self, estimator: Any = None, test_size: float = 0.20,
                 split_state: int = 1729) -> None:
        self.estimator = estimator
        self.test_size = test_size
        self.split_state = split_state

    def fit(self, X: pd.DataFrame, y: Any) -> "FitOnSplit":
        X_train, _, y_train, _ = train_test_split(
            X, np.asarray(y), test_size=self.test_size, random_state=self.split_state
        )
        self.estimator_ = clone(self.estimator).fit(X_train, y_train)
        self.classes_ = self.estimator_.classes_
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.estimator_.predict_proba(X)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.estimator_.predict(X)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    vote = VotingClassifier(
        estimators=[
            ("ab", AdaBoostClassifier(n_estimators=500, random_state=0)),
            ("etc", ExtraTreesClassifier(n_estimators=500, n_jobs=N_JOBS, criterion="gini",
                                         max_depth=5, random_state=0)),
            ("xgb", XGBClassifier(n_estimators=500, n_jobs=N_JOBS, max_depth=5,
                                  random_state=1729)),
            ("gbc", GradientBoostingClassifier(n_estimators=500, random_state=0)),
        ],
        weights=[1, 1, 1, 1],
        voting="soft",
    )
    return Pipeline(
        [
            ("constant", DropConstant()),
            ("dedup", DropDuplicates()),
            ("drop_id", DropID()),
            ("model", FitOnSplit(vote)),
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
