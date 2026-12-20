"""CES adapter: Kaggle kernel xiziling/roc-curve (E70 rules, 01.11.2026).

santander-customer-satisfaction: whether a customer is unsatisfied. The kernel's script
re-expressed as a scikit-learn Pipeline; the script itself is not executed. Line numbers
are those of roc-curve.py.

  constant — a column with zero standard deviation on the training table is dropped
             (l. 18–25).
  dedup    — a column equal (`np.array_equal`) to an earlier one is dropped (l. 27–37).
             ID is then taken out of the features (l. 40–44); here it never enters them.
  model    — the author's split: an unstratified train_test_split, 20 % held out
             (l. 46); everything below is fitted on the other 80 % only, the 20 % serve
             the author's printed AUC alone.
    select — SelectFromModel at its default threshold (mean importance) over an
             ExtraTreesClassifier of 47 trees, depth 47 (l. 50–57); the model sees the
             selected columns as a bare array, as the author's does.
    xgb    — XGBClassifier, 100 trees, depth 5, defaults otherwise (l. 67); the score is
             its probability of the positive class.

The model carried over: the script writes no submission. It fits six classifiers in a
loop (l. 61–80) and prints the ROC AUC of each on its 20 %; the one submission is
commented out and names xgboost (`#probs = xgb.predict_proba(test)`, l. 89–91; `xgb`
is the module there, so it could not run as written), so the XGBClassifier of the loop
is carried over. Not carried over: the five other classifiers of the loop (extra trees,
decision tree, extra tree, AdaBoost, gradient boosting), the shape printouts, the
printed AUCs and the ROC plot (l. 69–87).

Unseeded in the author's script: train_test_split and the ExtraTreesClassifier of the
selector draw from numpy's global generator, so no run of the original repeats. Both
take the run's model seed here (and xgboost's seed, which changes nothing: no row or
column subsampling).

Library drift (20.10/7): `cross_validation.train_test_split` is today's
`model_selection.train_test_split`; xgboost builds `hist` trees by default; the
ExtraTrees default max_features is "sqrt", the same as the author's "auto" for a
classifier.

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
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "xiziling/roc-curve"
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
        self.kept_ = [c for c in columns if c not in dropped and c != "ID"]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.kept_]


class OnAuthorSplit(ClassifierMixin, BaseEstimator):
    """l. 46: the estimator is fitted on the 80 % of train_test_split(test_size=0.2)."""

    def __init__(self, estimator: Any = None, test_size: float = 0.2,
                 random_state: int = 0) -> None:
        self.estimator = estimator
        self.test_size = test_size
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "OnAuthorSplit":
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        X_fit, _, y_fit, _ = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state
        )
        self.estimator_ = clone(self.estimator).fit(X_fit, y_fit)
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
    selector = ExtraTreesClassifier(n_estimators=47, max_depth=47, random_state=0, n_jobs=N_JOBS)
    model = XGBClassifier(n_estimators=100, max_depth=5, random_state=0, n_jobs=N_JOBS)
    fitted_on_split = Pipeline([("select", SelectFromModel(selector)), ("xgb", model)])
    return Pipeline(
        [
            ("constant", DropConstant()),
            ("dedup", DropDuplicates()),
            ("model", OnAuthorSplit(fitted_on_split)),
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
