"""CES adapter: Kaggle kernel mattkibassa/xgbclassifier-and-confusion-matrix (E70, 26.10.2026).

santander-customer-satisfaction: whether a customer is unsatisfied. The notebook
re-expressed as a scikit-learn Pipeline; the notebook itself is not executed. Cell
numbers are those of the .ipynb.

  constant — a column whose every value equals the one in the first row is dropped
             (cell 6, `(train != train.iloc[0]).any()`), fitted on the training rows.
  dedup    — a column equal to an earlier one (`np.array_equal`) is dropped (cells 8–9).
  select   — SelectFromModel over a RandomForestClassifier (random_state 0, defaults
             otherwise), threshold 0.002 of the Gini importance (cells 13, 15, 17); the
             model sees the selected columns as a bare array, as the author's does.
  model    — XGBClassifier, 110 trees, depth 4, seed 1729, defaults otherwise
             (cell 20); the score is its probability of the positive class (cell 30).

Kept as written: ID stays among the features (`train.iloc[:, :-1]` drops only TARGET,
cell 11); on the training part it is the forest's most important feature (0.25).
The author's `test` in cell 6 is a copy of the training table (`test = train.loc[...]`),
so his eval_set and his AUC (cells 20, 30) are measured on the training rows; the
eval_set has no early stopping and does not change the model, so it is left out.
Not carried over: the class shares (cell 4), the RF importances printout (cell 13),
confusion matrix, tree plot and precision-recall curve (cells 19–29), the submission
(cell 31: `predict_proba(X_test)` on every column, which the model trained on the selected
ones rejects; the file write is commented out).

Library drift (20.10/7): the defaults are today's — the forest has 100 trees (10 before
scikit-learn 0.22; the notebook ran on Python 3.6.4), xgboost builds `hist` trees.
With subsample and colsample 1 the xgboost seed changes nothing; the run's model seed
reaches it and the forest.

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
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "mattkibassa/xgbclassifier-and-confusion-matrix"
COMPETITION = "santander-customer-satisfaction"
TASK = "binary"
TARGET = "TARGET"
METRIC = "roc_auc"
MSS_COLUMNS = ("var15", "saldo_medio_var5_hace2", "saldo_medio_var5_ult1")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


class DropConstant(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: Any = None) -> "DropConstant":
        self.kept_ = list(X.columns[(X != X.iloc[0]).any().to_numpy()])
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


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    forest = RandomForestClassifier(random_state=0, n_jobs=N_JOBS)
    model = XGBClassifier(n_estimators=110, max_depth=4, random_state=1729, n_jobs=N_JOBS)
    return Pipeline(
        [
            ("constant", DropConstant()),
            ("dedup", DropDuplicates()),
            ("select", SelectFromModel(forest, threshold=0.002)),
            ("model", model),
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
