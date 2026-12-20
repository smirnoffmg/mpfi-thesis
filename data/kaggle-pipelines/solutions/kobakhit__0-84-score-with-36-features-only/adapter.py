"""CES adapter: Kaggle kernel kobakhit/0-84-score-with-36-features-only (E70, 05.11.2026).

santander-customer-satisfaction: whether a customer is unsatisfied. The author's script
re-expressed as a scikit-learn Pipeline; the script itself is not executed. Line numbers
are those of original/0-84-score-with-36-features-only.py.

  constant — a column whose standard deviation is 0 on the training rows is dropped
             (lines 17–24).
  dedup    — a column equal to an earlier one (`np.array_equal`) is dropped (lines 26–36).
  id       — ID is dropped from the features (lines 39–42).
  model    — fitted on the author's 80 % split of the training rows (`train_test_split`,
             test_size 0.20, random_state 1729, line 45; a seed the author fixed on a
             split stays fixed); on it SelectFromModel over an ExtraTreesClassifier
             (random_state 1729, defaults otherwise; default threshold, the mean
             importance; lines 49–50, 61–65), then XGBClassifier, 110 trees, depth 4,
             seed 1729, defaults otherwise (lines 71–74); the score is its probability of
             the positive class (line 81). The model sees the selected columns as a bare
             array, as the author's does.

The other 20 % of the training rows are the author's eval_set and his printed AUC
(lines 73–78); without early stopping the eval_set does not change the model, so it is
left out, but those rows stay out of the fit, as in the author's script.
Not carried over: the importance plot (lines 52–58), the shape printouts (46, 67), the
submission file (83–84).

Library drift (20.10/7): the defaults are today's — the extra-trees forest has 100 trees
(10 before scikit-learn 0.22), xgboost builds `hist` trees. With subsample and colsample 1
the xgboost seed changes nothing; the run's model seed reaches it and the forest.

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

NAME = "kobakhit/0-84-score-with-36-features-only"
COMPETITION = "santander-customer-satisfaction"
TASK = "binary"
TARGET = "TARGET"
METRIC = "roc_auc"
MSS_COLUMNS = ("var15", "saldo_medio_var5_hace2", "saldo_medio_var5_ult1")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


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


class DropColumns(BaseEstimator, TransformerMixin):
    def __init__(self, columns: tuple[str, ...] = ()) -> None:
        self.columns = columns

    def fit(self, X: pd.DataFrame, y: Any = None) -> "DropColumns":
        self.dropped_ = list(self.columns)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.drop(columns=self.dropped_)


class AuthorSplitFit(ClassifierMixin, BaseEstimator):
    """Line 45: the estimator is fitted on the author's 80 % split of the rows it gets."""

    def __init__(self, estimator: Any = None, test_size: float = 0.20, split_seed: int = 1729) -> None:
        self.estimator = estimator
        self.test_size = test_size
        self.split_seed = split_seed

    def fit(self, X: pd.DataFrame, y: Any) -> "AuthorSplitFit":
        X_train, _, y_train, _ = train_test_split(
            X, np.asarray(y), test_size=self.test_size, random_state=self.split_seed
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
    forest = ExtraTreesClassifier(random_state=1729, n_jobs=N_JOBS)
    model = XGBClassifier(n_estimators=110, max_depth=4, random_state=1729, n_jobs=N_JOBS)
    inner = Pipeline([("select", SelectFromModel(forest)), ("model", model)])
    return Pipeline(
        [
            ("constant", DropConstant()),
            ("dedup", DropDuplicates()),
            ("id", DropColumns(("ID",))),
            ("model", AuthorSplitFit(inner)),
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
