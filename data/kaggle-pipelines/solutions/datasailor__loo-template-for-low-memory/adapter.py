"""CES adapter: Kaggle kernel datasailor/loo-template-for-low-memory (E70, transfer of 04.11.2026).

bosch-production-line-performance: whether a part fails quality control. The kernel's
script re-expressed as a scikit-learn Pipeline; the script itself is not executed. Line
numbers are those of original/loo-template-for-low-memory.py.

  load     — the shared frame holds train_numeric only. The author also reads seven
             columns of train_categorical (l. 100–104) and, from train_date, two numbers
             per part (l. 129–137): DateCount, the count of non-empty cells of the row,
             and DateMedian, the row median; both are taken over the whole row of the
             date file, the Id column included (usecols None, l. 105), so DateCount is
             the number of dates plus one and the Id enters the median. They depend on
             the part's own row alone, so they are computed here once and kept as frame
             columns, as StartTime of the accepted dainq1594 adapter. The categorical
             columns are read for the frame's Ids and kept as text.
  split    — the training rows in file order are cut into a visible half (even rows,
             l. 202) and a blind half (odd rows, l. 203); the author's split is fixed,
             not seeded.
  encode   — each of the seven categorical columns, DateCount and DateMedian (l. 205–231)
             is replaced by the mean Response of its value over the visible half
             (`LeaveOneOut` with useLOO False, l. 72–88): a value unseen in the visible
             half or empty gets the mean of the encoded column over the frame being
             encoded — the blind half its own, the test (our holdout) its own (l. 88).
             The fourteen numeric columns stay as they are.
  model    — xgb.train (binary:logistic, eta 0.021, max_depth 7, colsample_bytree 0.82,
             min_child_weight 3, base_score 0.005, seed 0) for at most 50 rounds on the
             blind half only, stopping after 20 rounds without gain of the author's MCC
             (`eval_mcc`, l. 19–55, maximised) on the blind half itself (the watchlist
             holds the training matrix twice, l. 270); prediction with the first
             best_iteration + 1 trees (l. 241–298, one fold). Features in the author's
             order: Id and Response dropped from the merged table (l. 242), whose columns
             come in file order (read_csv with usecols keeps the file's order).

Not carried over: the printed MCC and importance on the training rows (l. 283–306), the
training-row predictions file (l. 308–314) and the labels at the threshold 0.08 (l. 320–324;
the decision is taken at the class share, 20.10/5). The submission carried over is the
probability file rawxgbsubmission (l. 316–319), from which the labels file is cut.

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

NAME = "datasailor/loo-template-for-low-memory"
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
# File order of train_categorical.csv and train_numeric.csv (the author's lists, l. 100–117).
CATEGORICAL = ['L1_S24_F1510', 'L1_S24_F1525', 'L1_S24_F1559', 'L1_S24_F1582',
               'L1_S24_F1827', 'L3_S32_F3851', 'L3_S32_F3854']
DATES = ['DateCount', 'DateMedian']
NUMERIC = ['L1_S24_F1303', 'L1_S24_F1316', 'L1_S24_F1604', 'L1_S24_F1632', 'L1_S24_F1695',
           'L1_S24_F1723', 'L1_S24_F1846', 'L3_S29_F3407', 'L3_S32_F3850', 'L3_S33_F3855',
           'L3_S33_F3865', 'L3_S36_F3930', 'L3_S38_F3952', 'L3_S47_F4168']
ENCODED = CATEGORICAL + DATES
FEATURES = CATEGORICAL + DATES + NUMERIC
PARAMS = {'objective': "binary:logistic", 'eta': 0.021, 'colsample_bytree': 0.82,
          'base_score': 0.005}


def mcc(tp: float, tn: float, fp: float, fn: float) -> float:
    sup = tp * tn - fp * fn
    inf = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    if inf == 0:
        return 0
    return sup / np.sqrt(inf)


def eval_mcc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """The author's best MCC over all thresholds (l. 19–49), kept as written."""
    idx = np.argsort(y_prob)
    y_true_sort = y_true[idx]
    n = y_true.shape[0]
    nump = 1.0 * np.sum(y_true)
    numn = n - nump
    tp, tn, fp, fn = nump, 0.0, numn, 0.0
    best_mcc = 0.0
    for i in range(n):
        if y_true_sort[i] == 1:
            tp -= 1.0
            fn += 1.0
        else:
            fp -= 1.0
            tn += 1.0
        new_mcc = mcc(tp, tn, fp, fn)
        if new_mcc >= best_mcc:
            best_mcc = new_mcc
    return best_mcc


def mcc_eval(y_prob: np.ndarray, dtrain: xgb.DMatrix) -> tuple[str, float]:
    return 'MCC', eval_mcc(dtrain.get_label(), y_prob)


class VisibleHalfMeans(BaseEstimator, TransformerMixin):
    """l. 72–88 and 224–231: means of Response by value over the rows it is fitted on."""

    def __init__(self, columns: tuple[str, ...] = tuple(ENCODED)) -> None:
        self.columns = columns

    def fit(self, X: pd.DataFrame, y: Any) -> "VisibleHalfMeans":
        frame = X.assign(**{TARGET: np.asarray(y)})
        self.means_ = {c: frame.groupby(c)[TARGET].mean() for c in self.columns}
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X[FEATURES].copy()
        for c in self.columns:
            x = X[c].map(self.means_[c]).astype(float)
            out[c] = x.fillna(x.mean()).to_numpy()
        return out


class EarlyStoppedXGB(ClassifierMixin, BaseEstimator):
    """l. 244–281: 50 rounds at most, stopping on the author's MCC over the training rows."""

    def __init__(self, random_state: int = 0, max_depth: int = 7, min_child_weight: int = 3,
                 num_rounds: int = 50, stopping_rounds: int = 20) -> None:
        self.random_state = random_state
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight
        self.num_rounds = num_rounds
        self.stopping_rounds = stopping_rounds

    def fit(self, X: pd.DataFrame, y: Any) -> "EarlyStoppedXGB":
        self.classes_ = np.unique(y)
        params = {**PARAMS, 'max_depth': self.max_depth, 'min_child_weight': self.min_child_weight,
                  'seed': self.random_state, 'nthread': N_JOBS}
        dtrain = xgb.DMatrix(X, np.asarray(y))
        self.booster_ = xgb.train(params, dtrain, num_boost_round=self.num_rounds,
                                  evals=[(dtrain, 'train'), (dtrain, 'val')],
                                  early_stopping_rounds=self.stopping_rounds,
                                  custom_metric=mcc_eval, maximize=True, verbose_eval=False)
        self.limit_ = self.booster_.best_iteration + 1
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        positive = self.booster_.predict(xgb.DMatrix(X), iteration_range=(0, self.limit_))
        return np.column_stack([1 - positive, positive])


def _read_for(name: str, ids: pd.Series, usecols: list[str] | None = None) -> pd.DataFrame:
    wanted = set(ids)
    path = frame_cli.DATA_DIR / COMPETITION / "data" / name
    parts = [chunk[chunk['Id'].isin(wanted)]
             for chunk in pd.read_csv(path, usecols=usecols, chunksize=CHUNKSIZE, low_memory=False)]
    return pd.concat(parts).set_index('Id').reindex(ids.to_numpy())


def date_stats(ids: pd.Series) -> pd.DataFrame:
    """l. 129–137 for the given Ids: count and median over the whole row, Id included."""
    rows = _read_for("train_date.csv.zip", ids).reset_index()
    return pd.DataFrame({'DateCount': rows.count(axis=1).to_numpy(),
                         'DateMedian': rows.median(axis=1).to_numpy()})


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    categorical = _read_for("train_categorical.csv.zip", frame['Id'], ['Id', *CATEGORICAL])
    for c in CATEGORICAL:
        frame[c] = categorical[c].astype(object).to_numpy()
    dates = date_stats(frame['Id'])
    for c in DATES:
        frame[c] = dates[c].to_numpy()
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("encode", VisibleHalfMeans()), ("model", EarlyStoppedXGB())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    encode, model = pipeline[:-1], pipeline.steps[-1][1]
    visible, blind = train.iloc[::2], train.iloc[1::2]
    encode.fit(visible, visible[TARGET].to_numpy())
    model.fit(encode.transform(blind), blind[TARGET].to_numpy())
    probabilities = model.predict_proba(encode.transform(held))[:, 1]
    metric = roc_auc_score(held[TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(train[TARGET].mean()))
    return RunResult(float(metric), held.index.to_numpy(), labels)
