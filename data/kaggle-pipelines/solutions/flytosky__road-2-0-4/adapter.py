"""CES adapter: Kaggle kernel flytosky/road-2-0-4 (E70, 01.11.2026).

bosch-production-line-performance: whether a part fails quality control. The kernel's
script re-expressed as a scikit-learn Pipeline; the script itself is not executed. Line
numbers are those of road-2-0-4.py.

  load     — the shared frame holds train_numeric only; the author reads from it Id and
             Response alone (l. 27–28) and from train_date one number per part, its
             StartTime, the earliest of its date columns (l. 30–49). It depends on the
             part's own row alone, so it is computed here once and kept as a frame
             column. The author pairs training and test chunks with zip, which on
             Kaggle's equal-sized files covers every row and on a holdout a quarter the
             size would leave most training rows at the placeholder -1; every row gets
             its own time, in the original as well (as dainq1594/kernel1e8a711495).
  features — over the training and test rows together, training part first (l. 52–65):
             f1, f2 the differences of Id to the previous and the next row in that order,
             f3, f4 the same after sorting by StartTime and Id; gaps take 9999999
             (l. 56–63). The model sees f1–f4 only, columns 3:7 of the joined table
             (l. 110, 115); Id, StartTime and every numeric column are not features.
  model    — XGBClassifier with the library's default rounds, binary:logistic,
             learning_rate 0.7, max_depth 4, min_child_weight 2, base_score the training
             part's class share (l. 74), seed 0 (l. 112–114), on every training row.

Not carried over: the commented-out xgb.train and xgb.cv code (l. 76–107, 129–135);
the decision at 0.5 of clf.predict (l. 116), since the decision is taken at the class
share (20.10/5); the files magic_featrues.csv and submission.csv (l. 66, 123), output
only. eval_metric='auc' of fit (l. 114) has no evaluation set and changes nothing; the
xgboost of today takes it on the estimator, silent is gone (20.10/7).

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
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult
from kaggle_frame import cli as frame_cli

NAME = "flytosky/road-2-0-4"
COMPETITION = "bosch-production-line-performance"
TASK = "binary"
TARGET = "Response"
METRIC = "roc_auc"
MSS_COLUMNS = ("L1_S24_F1316", "L1_S25_F2877", "L1_S24_F1255")  # 20.10/4
# The XGBoost settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("learning_rate", "max_depth", "min_child_weight")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
CHUNKSIZE = 50000
GAP = 9999999


class MagicFeatures(BaseEstimator, TransformerMixin):
    """Lines 52–65 over every row at once, in the order given."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "MagicFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        x = X[['Id', 'StartTime']].reset_index(drop=True)
        x['f1'] = x['Id'].diff().fillna(GAP)
        x['f2'] = x['Id'].iloc[::-1].diff().fillna(GAP)
        x = x.sort_values(by=['StartTime', 'Id'], ascending=True)
        x['f3'] = x['Id'].diff().fillna(GAP)
        x['f4'] = x['Id'].iloc[::-1].diff().fillna(GAP)
        return x.sort_index()[['f1', 'f2', 'f3', 'f4']]


class PriorXGB(ClassifierMixin, BaseEstimator):
    """XGBClassifier of l. 112–114 with base_score the class share of the rows it is fitted on (l. 74)."""

    def __init__(self, random_state: int = 0, learning_rate: float = 0.7, max_depth: int = 4,
                 min_child_weight: int = 2) -> None:
        self.random_state = random_state
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight

    def fit(self, X: Any, y: Any) -> "PriorXGB":
        y = np.asarray(y)
        prior = np.sum(y) / (1. * len(y))
        self.model_ = xgb.XGBClassifier(seed=self.random_state, learning_rate=self.learning_rate,
                                        objective='binary:logistic', max_depth=self.max_depth,
                                        min_child_weight=self.min_child_weight, base_score=prior,
                                        eval_metric='auc', n_jobs=N_JOBS)
        self.model_.fit(X, y)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        return self.model_.predict_proba(X)


def start_times(ids: pd.Series) -> pd.Series:
    """The earliest date of each part (l. 35–43), read from train_date for the given Ids."""
    wanted = set(ids)
    parts = []
    path = frame_cli.DATA_DIR / COMPETITION / "data/train_date.csv.zip"
    for tr in pd.read_csv(path, chunksize=CHUNKSIZE):
        tr = tr[tr['Id'].isin(wanted)]
        feats = np.setdiff1d(tr.columns, ['Id'])
        parts.append(pd.Series(tr[feats].min(axis=1).to_numpy(), index=tr['Id'].to_numpy()))
    return pd.concat(parts).reindex(ids.to_numpy())


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    frame['StartTime'] = start_times(frame['Id']).to_numpy()
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", MagicFeatures()), ("model", PriorXGB())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    model.fit(features.iloc[:len(train)], train[TARGET].to_numpy())
    probabilities = model.predict_proba(features.iloc[len(train):])[:, 1]
    metric = roc_auc_score(held[TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(train[TARGET].mean()))
    return RunResult(float(metric), held.index.to_numpy(), labels)
