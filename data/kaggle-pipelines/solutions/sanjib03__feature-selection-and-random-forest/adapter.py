"""CES adapter: Kaggle kernel sanjib03/feature-selection-and-random-forest (E70, 05.11.2026).

santander-customer-satisfaction: whether a customer is unsatisfied. The author's script
re-expressed as a scikit-learn Pipeline; the script itself is not executed. Line numbers
are those of feature-selection-and-random-forest.py.

  var3     — -999999 in var3 replaced by 0 (lines 37–38), on every row.
  constant — a column whose training std is 0 is dropped (lines 42–48), fitted on the
             training rows; ID and TARGET are dropped before (lines 29–33).
  dedup    — a later column equal to an earlier one (`np.array_equal`) is dropped
             (lines 53–63), fitted on the training rows.
  select   — a RandomForestClassifier (70 trees, max_depth 15, min_samples_leaf 50,
             min_samples_split 100, random_state 10; lines 67–71) fitted on the remaining
             columns; the 50 columns of highest Gini importance are kept, in the order of
             `np.argsort(importances)[::-1]` (lines 82–89).
  model    — GridSearchCV over RandomForestClassifier(random_state=10) with n_estimators
             50/80/100 × max_depth 5/10/15, 10-fold (unshuffled, stratified) CV scored by
             accuracy, refitted on the whole training part (lines 93–106); the score is the
             best forest's probability of the positive class (lines 109–111).

Not carried over: the listing of ../input (line 12) and the importance plot (lines 74–79),
which feed nothing into the submission. The search is transferred inside fit (02.11 g:
a search over a fixed model is not AutoML).

Behaviour on today's libraries (20.10/7): `sklearn.grid_search` is
`sklearn.model_selection`; the forest defaults are today's (100 trees, sqrt features);
under pandas 3 Copy-on-Write the author's `train_x['var3'].replace(..., inplace=True)` would
do nothing, here the replacement is done as the author meant (the original gets the same
patch, see original-env/patches.md).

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
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "sanjib03/feature-selection-and-random-forest"
COMPETITION = "santander-customer-satisfaction"
TASK = "binary"
TARGET = "TARGET"
METRIC = "roc_auc"
MSS_COLUMNS = ("var15", "saldo_medio_var5_hace2", "saldo_medio_var5_ult1")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED
AUTHOR_SEED = 10

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
N_SELECTED = 50
PARAM_GRID = {"n_estimators": [50, 80, 100], "max_depth": [5, 10, 15]}


class Var3Outliers(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: Any = None) -> "Var3Outliers":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.drop(columns=["ID"], errors="ignore").copy()
        out["var3"] = out["var3"].replace(-999999, 0)
        return out


class DropConstant(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: Any = None) -> "DropConstant":
        self.kept_ = [c for c in X.columns if not X[c].std() == 0]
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
                if columns[j] not in dropped and np.array_equal(v, X[columns[j]].to_numpy()):
                    dropped.add(columns[j])
        self.kept_ = [c for c in columns if c not in dropped]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.kept_]


class TopImportance(BaseEstimator, TransformerMixin):
    """Lines 67–89: the top columns of a forest's importances, in descending order."""

    def __init__(self, forest: Any = None, n: int = N_SELECTED) -> None:
        self.forest = forest
        self.n = n

    def fit(self, X: pd.DataFrame, y: Any = None) -> "TopImportance":
        self.forest_ = clone(self.forest).fit(X, y)
        indices = np.argsort(self.forest_.feature_importances_)[::-1]
        self.selected_ = [str(s) for s in X.columns[indices][: self.n]]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.selected_]


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    forest = RandomForestClassifier(max_depth=15, n_estimators=70, min_samples_leaf=50,
                                    min_samples_split=100, random_state=AUTHOR_SEED,
                                    n_jobs=N_JOBS)
    search = GridSearchCV(RandomForestClassifier(random_state=AUTHOR_SEED, n_jobs=N_JOBS),
                          PARAM_GRID, cv=10)
    return Pipeline(
        [
            ("var3", Var3Outliers()),
            ("constant", DropConstant()),
            ("dedup", DropDuplicates()),
            ("select", TopImportance(forest)),
            ("model", search),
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
