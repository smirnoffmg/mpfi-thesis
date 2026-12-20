"""CES adapter: Kaggle kernel remap1/xgb-quick-hack (E70).

bnp-paribas-cardif-claims-management: whether a claim can be accelerated. The kernel's
script re-expressed as a scikit-learn Pipeline; the script itself is not executed. Line
numbers are those of xgb-quick-hack.py.

  prepare — v22 and v91 dropped; gaps in the 17 listed categorical columns take the
            column's most frequent training value, in both parts; those columns one-hot
            coded by a DictVectorizer fitted on the training rows and appended after the
            numeric ones; remaining gaps take the means of the rows being prepared: the
            training part its own means, the holdout its own (l. 23–83; l. 82–83 fill
            test with test.mean(), kept as written).
  model   — xgboost (binary:logistic, eta 0.05, subsample 0.67, colsample_bytree 0.9,
            depth 6, logloss), 1500 rounds with early stopping after 100 on the
            validation rows (l. 87–122). The author trains on the first 75 % of the
            training rows and validates on the last 25 %, unshuffled (l. 78–80, 102–103);
            the categories, modes and means come from all training rows.

Not transferred: the `ls ../input` print and the describe() print (output only), the
unused `random` import, and the submission file (l. 124). The author sets no xgboost
seed (0 by default; 01.11 (a)); here the run's model seed. Today's scikit-learn names
DictVectorizer columns with get_feature_names_out (20.10/7).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "remap1/xgb-quick-hack"
COMPETITION = "bnp-paribas-cardif-claims-management"
TASK = "binary"
TARGET = "target"
METRIC = "roc_auc"
MSS_COLUMNS = ("v22", "v50", "v56")  # 20.10/4
# The XGBoost settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "min_child_weight")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
CAT_COLS = ['v3', 'v24', 'v30', 'v31', 'v47', 'v52', 'v56', 'v66', 'v71', 'v74', 'v75', 'v79', 'v107',
            'v110', 'v112', 'v113', 'v125']
ROUNDS = 1500


class AuthorPrepare(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorPrepare":
        train = X.drop(columns=['v22', 'v91'])
        self.nas_ = {c: train[c].value_counts().index[0] for c in CAT_COLS}
        filled = train.assign(**{c: train[c].fillna(v) for c, v in self.nas_.items()})
        self.vectorizer_ = DictVectorizer(sparse=False).fit(filled[CAT_COLS].T.to_dict().values())
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        part = X.drop(columns=['v22', 'v91'])
        filled = part.assign(**{c: part[c].fillna(v) for c, v in self.nas_.items()})
        vec = pd.DataFrame(self.vectorizer_.transform(filled[CAT_COLS].T.to_dict().values()),
                           columns=self.vectorizer_.get_feature_names_out(), index=filled.index)
        joined = filled.drop(columns=CAT_COLS).join(vec)
        # The author fills each part with its own means (l. 82-83), the holdout included.
        return joined.fillna(joined.mean()).drop(columns=['ID'], errors='ignore')


class EarlyStoppedXGB(ClassifierMixin, BaseEstimator):
    # min_child_weight is the library's default of 1, which the author leaves unset.
    def __init__(self, random_state: int = 0, max_depth: int = 6,
                 min_child_weight: float = 1.0) -> None:
        self.random_state = random_state
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight

    def fit(self, X: Any, y: Any, X_valid: Any = None, y_valid: Any = None) -> "EarlyStoppedXGB":
        self.classes_ = np.unique(y)
        params = {"objective": "binary:logistic", "eta": 0.05, "subsample": 0.67, "colsample_bytree": 0.9,
                  "silent": 1, "max_depth": self.max_depth, "eval_metric": "logloss", "n_estimators": 100,
                  "min_child_weight": self.min_child_weight,
                  "seed": self.random_state, "nthread": N_JOBS}
        xgtrain = xgb.DMatrix(X, label=y)
        xgval = xgb.DMatrix(X_valid, label=y_valid)
        self.booster_ = xgb.train(list(params.items()), xgtrain, ROUNDS, [(xgtrain, 'train'), (xgval, 'val')],
                                  early_stopping_rounds=100, verbose_eval=False)
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        positive = self.booster_.predict(xgb.DMatrix(X))
        return np.column_stack([1 - positive, positive])


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("prepare", AuthorPrepare()), ("model", EarlyStoppedXGB())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    train = frame.loc[~test]
    y = train[TARGET].to_numpy()
    X = np.asarray(prepare.fit_transform(train.drop(columns=[TARGET])), dtype=float)
    held = np.asarray(prepare.transform(frame.loc[test].drop(columns=[TARGET])), dtype=float)
    trainend = int(0.75 * len(train))
    model.fit(X[:trainend], y[:trainend], X[trainend:], y[trainend:])
    probabilities = model.predict_proba(held)[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
