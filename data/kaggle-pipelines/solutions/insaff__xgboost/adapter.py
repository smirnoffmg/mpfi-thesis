"""CES adapter: Kaggle kernel insaff/xgboost (E70, 01.11.2026).

bnp-paribas-cardif-claims-management: whether a claim can be accelerated. The kernel's
script re-expressed as a scikit-learn Pipeline; the script itself is not executed. Line
numbers are those of xgboost.py.

  encode — ID and 31 listed columns dropped (l. 14–19); every text column label coded
           by a LabelEncoder fitted on the training part and the holdout together, as
           the author fits it on train and test appended (l. 21–35); the matrix taken
           as floats, gaps left to xgboost (l. 44–51).
  model  — XGBClassifier (binary:logistic, max_depth 7, 300 trees, learning rate 0.05,
           subsample 1, colsample_bytree 0.9, seed 2100; l. 66–68), stopping after 35
           rounds without a better logloss on 15 % of the rows it is given, drawn by
           train_test_split with random_state 1 (l. 57–59, 71), predicting with the best
           iteration (l. 89).

The author's seed 2100 is here the run's model seed; the validation split keeps the
author's random_state 1. Not carried over: the logloss printout (l. 74–85), the unused
DMatrix objects (l. 62–63) and the submission file (l. 90–91).

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
text columns are taken as object, as pandas read them in 2016 (pandas 3 reads them as
str, which the author's `dtype == 'object'` would miss); LabelEncoder sorts a gap after
the categories and gives it a code of its own; xgboost takes early stopping and the
metric on the estimator, and predict_proba uses the best iteration (best_ntree_limit is
gone).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "insaff/xgboost"
COMPETITION = "bnp-paribas-cardif-claims-management"
TASK = "binary"
TARGET = "target"
METRIC = "roc_auc"
MSS_COLUMNS = ("v22", "v50", "v56")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
DROPPED = ['v8', 'v23', 'v25', 'v31', 'v36', 'v37', 'v46', 'v51', 'v53', 'v54', 'v63', 'v73', 'v75',
           'v79', 'v81', 'v82', 'v89', 'v92', 'v95', 'v105', 'v107', 'v108', 'v109', 'v110', 'v116',
           'v117', 'v118', 'v119', 'v123', 'v124', 'v128']


def _as_object(X: pd.DataFrame) -> pd.DataFrame:
    text = [c for c in X.columns if X[c].dtype == object or pd.api.types.is_string_dtype(X[c])]
    out = X.astype({c: object for c in text})
    for c in text:
        out[c] = out[c].where(out[c].notna(), np.nan)
    return out


class AuthorEncode(BaseEstimator, TransformerMixin):
    """Lines 14–51; fitted on every row the author's train.append(test) holds."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorEncode":
        train = _as_object(X.drop(columns=['ID', *DROPPED], errors='ignore'))
        self.encoders_ = {f: LabelEncoder().fit(list(train[f].values))
                          for f in train.columns if train[f].dtype == 'object'}
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        train = _as_object(X.drop(columns=['ID', *DROPPED], errors='ignore'))
        for f, lbl in self.encoders_.items():
            train[f] = lbl.transform(list(train[f].values))
        return np.array(train).astype(float)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    model = xgb.XGBClassifier(missing=np.nan, max_depth=7, n_estimators=300, learning_rate=0.05,
                              subsample=1, colsample_bytree=0.9, random_state=2100,
                              objective='binary:logistic', early_stopping_rounds=35,
                              eval_metric="logloss", n_jobs=N_JOBS)
    return Pipeline([("encode", AuthorEncode()), ("model", model)])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    train, held = frame.loc[~test], frame.loc[test]
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    prepare.fit(pd.concat([train, held]).drop(columns=[TARGET]))
    X = prepare.transform(train.drop(columns=[TARGET]))
    X_held = prepare.transform(held.drop(columns=[TARGET]))
    X_fit, X_eval, y_fit, y_eval = train_test_split(X, train[TARGET].to_numpy(), test_size=0.15,
                                                    random_state=1)
    model.fit(X_fit, y_fit, eval_set=[(X_eval, y_eval)], verbose=False)
    probabilities = model.predict_proba(X_held)[:, 1]
    metric = roc_auc_score(held[TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(train[TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
