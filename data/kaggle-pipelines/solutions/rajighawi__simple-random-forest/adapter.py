"""CES adapter: Kaggle kernel rajighawi/simple-random-forest (E70, 04.11.2026).

santander-customer-satisfaction: whether a customer is unsatisfied. The script
re-expressed as a scikit-learn Pipeline; the script itself is not executed. Line
numbers are those of original/simple-random-forest.py.

  features — every column of the training table but ID and TARGET, in the table's
             order, as a bare array (lines 8–11, `drop(['ID','TARGET'], axis=1).values`).
  model    — RandomForestClassifier, 100 trees, max_depth 17, random_state 1, defaults
             otherwise (line 13), fitted on the training rows (line 19); the score is its
             probability of the positive class (lines 20, 22).

The author's forest seed 1 is the run's model seed here; the author run is seed 1.
Not carried over: the 5-fold cross-validated AUC on the training table (lines 15–16,
printed only; cross_val_score fits clones and leaves `clf` unfitted) and the submission
file (line 23).

Library drift (20.10/7): `sklearn.cross_validation` no longer exists (the script's CV
printout is the only user); the forest's defaults are today's (criterion gini,
max_features "sqrt", which equals the old "auto" for a classifier, bootstrap on).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5): the top
share of scores is positive.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "rajighawi/simple-random-forest"
COMPETITION = "santander-customer-satisfaction"
TASK = "binary"
TARGET = "TARGET"
METRIC = "roc_auc"
MSS_COLUMNS = ("var15", "saldo_medio_var5_hace2", "saldo_medio_var5_ult1")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


class AuthorColumns(BaseEstimator, TransformerMixin):
    """Lines 10–11: every column but ID, as a bare array."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorColumns":
        return self

    def transform(self, X: pd.DataFrame) -> Any:
        return X.drop(columns=["ID"]).to_numpy()


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    model = RandomForestClassifier(n_estimators=100, max_depth=17, random_state=1, n_jobs=N_JOBS)
    return Pipeline([("features", AuthorColumns()), ("model", model)])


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
