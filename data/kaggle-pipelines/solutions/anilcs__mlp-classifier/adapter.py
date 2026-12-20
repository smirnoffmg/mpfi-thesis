"""CES adapter: Kaggle kernel anilcs/mlp-classifier (E70, 06.11.2026).

santander-customer-satisfaction: whether a customer is unsatisfied. The kernel's script
re-expressed as a scikit-learn Pipeline; the script itself is not executed. Line numbers
are those of mlp-classifier.py.

  constant — a column with zero standard deviation on the training rows is dropped
             (l. 16–23).
  dedup    — a column equal (`np.array_equal`) to an earlier one is dropped (l. 25–36).
  drop_id  — ID leaves the features (l. 38).
  scale    — StandardScaler fitted on the training rows (l. 47–51).
  model    — MLPClassifier (adam, relu, one hidden layer of 100 by default, beta_1 0.6,
             beta_2 0.9, alpha 0.001, learning_rate_init 0.01, early stopping on a 30 %
             validation split, max_iter 14000, random_state 1235 at the author's run;
             l. 53–67); the score is its probability of the positive class (l. 71).

Kept as written: the author runs the constant and duplicate checks over the training table
with ID and TARGET in it; ID is never constant nor equal to a feature, TARGET is the last
column, so it could only be dropped as a copy of a feature, which it is not on our part.
`warm_start=True` does nothing on a single fit; `learning_rate='adaptive'` applies to the
sgd solver only and the author's solver is adam, so it does nothing either (both as in the
author's run). Not carried over: the training AUC printout (l. 72) and the prints;
imports of xgboost, RandomForestClassifier, OneClassSVM, Pipeline and matplotlib are
unused by the script.

Library drift (20.10/7): today's scikit-learn holds out the early-stopping split
stratified by class (whether the author's 2016 scikit-learn did is unverified).

BLAS threads are capped at CES_N_JOBS (threadpoolctl) while the pipeline fits and predicts.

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
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "anilcs/mlp-classifier"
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


class DropId(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: Any = None) -> "DropId":
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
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
    model = MLPClassifier(
        activation="relu",
        beta_1=0.6,
        beta_2=0.9,
        alpha=0.001,
        early_stopping=True,
        shuffle=True,
        warm_start=True,
        validation_fraction=0.3,
        learning_rate_init=0.01,
        max_iter=14000,
        random_state=1235,
        learning_rate="adaptive",
    )
    return Pipeline(
        [
            ("constant", DropConstant()),
            ("dedup", DropDuplicates()),
            ("drop_id", DropId()),
            ("scale", StandardScaler()),
            ("model", model),
        ]
    )


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    with threadpool_limits(N_JOBS):
        pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
        probabilities = pipeline.predict_proba(features.loc[test])[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    share = float(frame.loc[~test, TARGET].mean())
    labels = kaggle.labels_at_share(probabilities, share)
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
