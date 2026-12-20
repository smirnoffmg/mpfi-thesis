"""CES adapter: Kaggle kernel thuybach/kernel45d2f21b5d (E70, 01.11.2026).

bosch-production-line-performance: whether a part fails quality control. The kernel's
script re-expressed as a scikit-learn Pipeline; the script itself is not executed. Line
numbers are those of kernel45d2f21b5d.py.

  load     — the shared frame holds train_numeric only; the author also reads
             train_date for one number per part, its StartTime, the earliest of its
             date columns (l. 76–84). It depends on the part's own row alone, so it is
             computed here once and kept as a frame column. The author pairs training
             and test chunks with zip, which on Kaggle's equal-sized files covers every
             row and on a holdout a quarter the size would leave most training rows
             without a time; every row gets its own, in the original as well (as in
             dainq1594/kernel1e8a711495, 20.10/7).
  features — over the training and test rows together, training part first (l. 88–99):
             id1, id2 the differences of Id to the previous and the next row in that
             order, id3, id4 the same after sorting by StartTime and Id; gaps take 0
             (l. 113–114). The model sees Id, the 20 listed numeric columns ("from
             faron kernel", l. 64–68) in file order and id1–id4; StartTime itself is
             dropped (l. 116–118).
  model    — xgb.train with the library's default 10 rounds (num_round=10 is set but not
             passed; binary:logistic, lr 0.1, depth 4, min_child_weight 2, subsample and
             colsample_bytree 0.7, base_score 0.0058112, seed 0) on every training row
             (l. 133–151, 168–169).

Not carried over: the threshold that maximises MCC on an unseeded random 30 % of the
training rows (l. 122–164, with its plot), since the decision is taken at the class
share (20.10/5); the split reaches only that threshold, not the model of l. 168. The
listing of /kaggle/input (l. 11–14, 34–39) and the submission file (l. 171–173).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).

Data: the competition's training frame as check-data built it (E65) with StartTime from
train_date.csv.zip, cached as <data_dir>/frame.parquet on first load.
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

NAME = "thuybach/kernel45d2f21b5d"
COMPETITION = "bosch-production-line-performance"
TASK = "binary"
TARGET = "Response"
METRIC = "roc_auc"
MSS_COLUMNS = ("L1_S24_F1316", "L1_S25_F2877", "L1_S24_F1255")  # 20.10/4
# The XGBoost settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "min_child_weight")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
CHUNKSIZE = 50000
FEAT = ['L3_S38_F3960', 'L3_S33_F3865', 'L3_S38_F3956', 'L3_S33_F3857',
        'L3_S29_F3321', 'L1_S24_F1846', 'L3_S32_F3850', 'L3_S29_F3354',
        'L3_S29_F3324', 'L3_S35_F3889', 'L0_S1_F28', 'L1_S24_F1844',
        'L3_S29_F3376', 'L0_S0_F22', 'L3_S33_F3859', 'L3_S38_F3952',
        'L3_S30_F3754', 'L2_S26_F3113', 'L3_S30_F3759', 'L0_S5_F114']


class MagicFeatures(BaseEstimator, TransformerMixin):
    """Lines 88–118 over every row at once, in the order given."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "MagicFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        x = X[['Id', 'StartTime']].reset_index(drop=True)
        x['id1'] = x['Id'].diff()
        x['id2'] = x['Id'][::-1].diff()
        x = x.sort_values(by=['StartTime', 'Id'], ascending=True)
        x['id3'] = x['Id'].diff()
        x['id4'] = x['Id'][::-1].diff()
        x = x.sort_index()
        used = [c for c in X.columns if c in FEAT or c == 'Id']
        features = X[used].reset_index(drop=True)
        features[['id1', 'id2', 'id3', 'id4']] = x[['id1', 'id2', 'id3', 'id4']].fillna(0)
        return features


class DefaultRoundsXGB(ClassifierMixin, BaseEstimator):
    def __init__(self, random_state: int = 0, max_depth: int = 4, min_child_weight: int = 2) -> None:
        self.random_state = random_state
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight

    def fit(self, X: Any, y: Any) -> "DefaultRoundsXGB":
        self.classes_ = np.unique(y)
        xgb_params = {'seed': self.random_state, 'colsample_bytree': 0.7, 'silent': 1, 'subsample': 0.7,
                      'learning_rate': 0.1, 'objective': 'binary:logistic', 'max_depth': self.max_depth,
                      'num_parallel_tree': 1, 'min_child_weight': self.min_child_weight,
                      'eval_metric': 'auc',
                      'base_score': 0.00581120, 'nthread': N_JOBS}
        self.booster_ = xgb.train(xgb_params, xgb.DMatrix(np.asarray(X), label=y))
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        positive = self.booster_.predict(xgb.DMatrix(np.asarray(X)))
        return np.column_stack([1 - positive, positive])


def start_times(ids: pd.Series) -> pd.Series:
    """The earliest date of each part (l. 76–84), read from train_date for the given Ids."""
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
    return Pipeline([("features", MagicFeatures()), ("model", DefaultRoundsXGB())])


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
