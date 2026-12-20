"""CES adapter: Kaggle kernel chridam/road-2-0-4-fork (E70, 2026-11-01).

bosch-production-line-performance: whether a part fails quality control. The kernel's
script re-expressed as a scikit-learn Pipeline; the script itself is not executed. Line
numbers are those of road-2-0-4-fork.py.

  load     — the shared frame holds train_numeric only; the author also reads seven
             columns of train_categorical and five of train_date (GrabData, l. 184–213),
             joined here by Id at load, read as the author reads them (no dtype, so the
             categories stay strings). His mindate, the earliest of the date columns
             get_date_features keeps (every S24 and S25 column, the first column of each
             other station, l. 11–36), is one number from the part's own row and is kept
             as a frame column (l. 40–83), as dainq1594's StartTime.
  gaps     — over the training and test rows together, sorted by mindate and Id
             (l. 85–92): mindate_id_diff, the difference of Id to the previous row in that
             order, and mindate_id_diff_reverse, minus the difference to the next one.
  halves   — the training part in Id order (the order of the author's merges, l. 214–249)
             is split by position: even rows "visible", odd rows "blind" (l. 253–254).
  encode   — each of the seven categorical and five date columns is replaced by the mean
             Response of the visible rows with the same value (LeaveOneOut with
             useLOO=False, l. 156–172, 256–262); values not seen there and gaps take the
             mean of the encoded column over the rows being encoded (the blind rows, or
             the test rows). The visible rows are used for nothing else.
  model    — xgb.train on the blind rows only (l. 269–311): binary:logistic, eta 0.021,
             depth 7, colsample_bytree 0.82, min_child_weight 3, base_score 0.005, seed 0
             (fold 0 of one), 50 rounds with early stopping after 20 on the author's best
             MCC over all cuts (mcc, eval_mcc, mcc_eval, l. 94–139) of the training rows
             themselves (the watchlist holds the blind rows twice); prediction with the
             best iteration (l. 312–330).
             Features in the author's order: categorical, date, numeric columns in file
             order, then mindate and the two gaps; Id and Response are dropped (l. 273–275).

Not carried over: the in-sample MCC and its threshold printed on the training rows
(l. 316–321, 335–339), the feature importance and its xgb.fmap file (l. 142–153, 332–333),
the three submission files and the fixed 0.08 cut (l. 341–357): the decision is taken at
the class share (20.10/5).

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

NAME = "chridam/road-2-0-4-fork"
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
# File order, which is the order of the author's columns after usecols and the merges.
CAT_COLS = ['L1_S24_F1510', 'L1_S24_F1525', 'L1_S24_F1559', 'L1_S24_F1582', 'L1_S24_F1827',
            'L3_S32_F3851', 'L3_S32_F3854']
DATE_COLS = ['L3_S30_D3496', 'L3_S30_D3501', 'L3_S30_D3506', 'L3_S30_D3511', 'L3_S30_D3516']
NUM_COLS = ['L0_S0_F22', 'L0_S1_F28', 'L0_S5_F114', 'L1_S24_F1604', 'L1_S24_F1632', 'L1_S24_F1695',
            'L1_S24_F1723', 'L1_S24_F1844', 'L1_S24_F1846', 'L2_S26_F3113', 'L3_S29_F3321',
            'L3_S29_F3324', 'L3_S29_F3354', 'L3_S29_F3376', 'L3_S29_F3407', 'L3_S30_F3754',
            'L3_S30_F3759', 'L3_S32_F3850', 'L3_S33_F3855', 'L3_S33_F3857', 'L3_S33_F3859',
            'L3_S33_F3865', 'L3_S35_F3889', 'L3_S38_F3952', 'L3_S38_F3956', 'L3_S38_F3960']
ENCODED = CAT_COLS + DATE_COLS


class MindateGaps(BaseEstimator, TransformerMixin):
    """Lines 85–92 over every row at once; returns the model's columns in the author's order."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "MindateGaps":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        x = X[['Id', 'mindate']].reset_index(drop=True)
        x = x.sort_values(by=['mindate', 'Id'])
        diff = x['Id'].diff().to_numpy()
        reverse = np.full_like(diff, np.nan)
        reverse[0:-1] = -diff[1:]
        x['mindate_id_diff'] = diff
        x['mindate_id_diff_reverse'] = reverse
        x = x.sort_index()
        used = [c for c in [*ENCODED, *NUM_COLS, 'mindate'] if c in X.columns]
        features = X[used].reset_index(drop=True)
        features[['mindate_id_diff', 'mindate_id_diff_reverse']] = x[['mindate_id_diff',
                                                                      'mindate_id_diff_reverse']]
        return features


class VisibleTargetMeans(BaseEstimator, TransformerMixin):
    """LeaveOneOut(visible, rows, col, False), l. 156–172: the visible rows' mean target by value."""

    def __init__(self, columns: tuple[str, ...] = tuple(ENCODED)) -> None:
        self.columns = columns

    def fit(self, X: pd.DataFrame, y: Any) -> "VisibleTargetMeans":
        y = pd.Series(np.asarray(y), index=X.index)
        self.means_ = {c: y.groupby(X[c]).mean() for c in self.columns if c in X.columns}
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for c, means in self.means_.items():
            if c in X.columns:
                x = X[c].map(means).astype(float)
                X[c] = x.fillna(x.mean()).to_numpy()
        return X


def _mcc(tp: float, tn: float, fp: float, fn: float) -> float:
    sup = tp * tn - fp * fn
    inf = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    if inf == 0:
        return 0
    return sup / np.sqrt(inf)


def _best_mcc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """eval_mcc, l. 103–133: the best MCC over every cut of the sorted scores."""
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
        new_mcc = _mcc(tp, tn, fp, fn)
        if new_mcc >= best_mcc:
            best_mcc = new_mcc
    return best_mcc


def _mcc_eval(y_prob: np.ndarray, dtrain: xgb.DMatrix) -> tuple[str, float]:
    return 'MCC', _best_mcc(dtrain.get_label(), y_prob)


class MccStoppedXGB(ClassifierMixin, BaseEstimator):
    def __init__(self, random_state: int = 0, max_depth: int = 7, min_child_weight: int = 3) -> None:
        self.random_state = random_state
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight

    def fit(self, X: pd.DataFrame, y: Any) -> "MccStoppedXGB":
        self.classes_ = np.unique(y)
        params = {'objective': "binary:logistic", 'eta': 0.021, 'max_depth': self.max_depth,
                  'colsample_bytree': 0.82, 'min_child_weight': self.min_child_weight,
                  'base_score': 0.005, 'seed': self.random_state, 'nthread': N_JOBS}
        dtrain = xgb.DMatrix(X, np.asarray(y))
        self.booster_ = xgb.train(params, dtrain, num_boost_round=50,
                                  evals=[(dtrain, 'train'), (dtrain, 'val')],
                                  early_stopping_rounds=20, custom_metric=_mcc_eval,
                                  maximize=True, verbose_eval=False)
        self.limit_ = self.booster_.best_iteration + 1
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        positive = self.booster_.predict(xgb.DMatrix(X), iteration_range=(0, self.limit_))
        return np.column_stack([1 - positive, positive])


def _useful_date_columns(columns: list[str]) -> list[str]:
    """get_date_features, l. 11–36: Id, every S24 and S25 column, the first of each other station."""
    seen = np.zeros(52)
    rv = []
    for f in columns:
        if f == 'Id' or 'S24' in f or 'S25' in f:
            rv.append(f)
            continue
        station = int(f.split('_')[1][1:])
        if seen[station]:
            continue
        seen[station] = 1
        rv.append(f)
    return rv


def _side_columns(ids: pd.Series) -> pd.DataFrame:
    """The author's categorical and date columns and mindate for the given Ids, by Id."""
    folder = frame_cli.DATA_DIR / COMPETITION / "data"
    wanted = set(ids)
    cats = [chunk[chunk['Id'].isin(wanted)] for chunk in
            pd.read_csv(folder / "train_categorical.csv.zip", usecols=['Id', *CAT_COLS],
                        chunksize=CHUNKSIZE, low_memory=False)]
    date_path = folder / "train_date.csv.zip"
    useful = _useful_date_columns(list(pd.read_csv(date_path, nrows=0).columns))
    mindate_from = [c for c in useful if c != 'Id']
    dates = []
    for chunk in pd.read_csv(date_path, usecols=sorted(set(useful) | set(DATE_COLS)),
                             chunksize=CHUNKSIZE, low_memory=False):
        chunk = chunk[chunk['Id'].isin(wanted)]
        part = chunk[['Id', *DATE_COLS]].copy()
        part['mindate'] = chunk[mindate_from].min(axis=1).values
        dates.append(part)
    side = pd.concat(cats).merge(pd.concat(dates), on='Id')
    return side.set_index('Id').reindex(ids.to_numpy())


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    side = _side_columns(frame['Id'])
    for c in side.columns:
        frame[c] = side[c].to_numpy()
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("gaps", MindateGaps()), ("encode", VisibleTargetMeans()),
                     ("model", MccStoppedXGB())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train = frame.loc[~test].sort_values('Id', kind='stable')
    held = frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    transductive, model = pipeline.steps[0][1], pipeline.steps[-1][1]
    encode = pipeline[1:-1]
    features = transductive.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    rows, y = features.iloc[:len(train)], train[TARGET].to_numpy()
    encode.fit(rows.iloc[::2], y[::2])
    model.fit(encode.transform(rows.iloc[1::2]), y[1::2])
    probabilities = model.predict_proba(encode.transform(features.iloc[len(train):]))[:, 1]
    metric = roc_auc_score(held[TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(train[TARGET].mean()))
    return RunResult(float(metric), held.index.to_numpy(), labels)
