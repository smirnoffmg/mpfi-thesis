"""CES adapter: Kaggle kernel vishallakha/bos-ch-ewbaccaa (E70, 06.11.2026).

bosch-production-line-performance: whether a part fails quality control. The kernel's
script re-expressed as a scikit-learn Pipeline; the script itself is not executed. Line
numbers are those of original/bos-ch-ewbaccaa.py.

  load     — the shared frame holds train_numeric only. The author also reads seven
             columns of train_categorical and six of train_date (GrabData, l. 310–399,
             lists l. 321–342), the start time of each part, the earliest of all its date
             columns (l. 548–563), and its "mindate", the earliest of the first date
             column of every station and of every column of stations 24 and 25
             (get_date_features and get_mindate, l. 15–89). These depend on the part's own
             row alone, so they are read once for the frame's Ids from the competition's
             train_date and train_categorical and kept as frame columns (as the accepted
             dainq1594 keeps StartTime).
  features — `AuthorFeatures`, over the training part and the holdout together, training
             part first (`first_part` rows), as the author's train and test files:
             * StartTime (l. 550–563): the author fills it in one loop over pairs of
               35000-row chunks of the training and test date files (`zip`, l. 554); the
               loop stops with the shorter file and the rows it never reaches keep -1. On
               Kaggle the two files are of equal length; on our parts the holdout is a
               single chunk, so only the first 35000 training rows get their time.
               Transferred as written (05.11 v).
             * test_1, test_2 (l. 568–572): difference of Id to the previous and the next
               row in file order, train then test; test_3, test_4 (l. 574–577) the same
               after sorting by StartTime and Id; gaps 9999999.
             * mindate_id_diff, mindate_id_diff_reverse (getdf_mindate, l. 91–102): the
               same differences after sorting by mindate and Id, train and test together.
             Columns keep the order in which the author's read_csv(usecols=...) returns
             them, the files' own order (it decides which columns colsample_bytree draws).
  model    — `BlindHalfXGB` (l. 408–421 and Train, l. 427–490): the training part in its
             row order is split into even rows (visible) and odd rows (blind); the seven
             categorical, six date, StartTime and test_1–test_4 columns of the blind rows
             and of the test rows are replaced by the visible rows' mean Response per exact
             value (`LeaveOneOut` with useLOO False, l. 167–183), values unseen in the
             visible rows by the mean of the encoded column over the same rows (blind or
             test). xgb.train on the blind rows (binary:logistic, eta 0.06, max_depth 7,
             colsample_bytree 0.81, min_child_weight 3, base_score 0.005, seed 0,
             l. 435–446 and 463) for at most 60 rounds, stopping after 20 without a gain of
             the author's MCC (`eval_mcc`, l. 114–150) on the blind rows themselves; the
             test prediction uses the first best_iteration + 1 trees (l. 472, 488).

Not carried over: the printed MCC and matthews_corrcoef on the training rows (l. 474–483,
496–500), the unused Train32_33_34, Test32_33_34 and get_importance (l. 153–308; their
calls are commented out), and the three label files at thresholds 0.2, 0.3 and 0.4
(l. 526–536): the competition is scored here by ROC AUC, so the probabilities behind
them are returned, labels at the class share (20.10/5).

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
xgboost 3 takes the metric as `custom_metric` and computes it after its default logloss,
so the MCC is still the last metric and the one early stopping watches; the tree limit
is an iteration range.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).

Data: the competition's training frame as check-data built it (E65) with the columns
above, cached as <data_dir>/frame.parquet on first load.
"""

import math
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

NAME = "vishallakha/bos-ch-ewbaccaa"
COMPETITION = "bosch-production-line-performance"
TASK = "binary"
TARGET = "Response"
METRIC = "roc_auc"
MSS_COLUMNS = ("L1_S24_F1316", "L1_S25_F2877", "L1_S24_F1255")  # 20.10/4
# The XGBoost settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "min_child_weight")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
CHUNKSIZE = 35000
READ_CHUNK = 50000
CATEGORICAL = ['L1_S24_F1510', 'L1_S24_F1525', 'L1_S24_F1559', 'L1_S24_F1582',
               'L1_S24_F1827', 'L3_S32_F3851', 'L3_S32_F3854']
DATES = ['L3_S30_D3496', 'L3_S30_D3501', 'L3_S30_D3506', 'L3_S30_D3511',
         'L3_S30_D3516', 'L3_S33_D3856']
EXTRA = ['StartTime', 'test_1', 'test_2', 'test_3', 'test_4']
NUMERIC = ['L0_S0_F0', 'L0_S0_F16', 'L0_S0_F20', 'L1_S24_F1604', 'L1_S24_F1632',
           'L1_S24_F1695', 'L1_S24_F1723', 'L1_S24_F1846', 'L3_S29_F3407',
           'L3_S30_F3749', 'L3_S30_F3759', 'L3_S32_F3850', 'L3_S33_F3855',
           'L3_S33_F3865', 'L3_S38_F3952']
MINDATE = ['mindate', 'mindate_id_diff', 'mindate_id_diff_reverse']
ENCODED = CATEGORICAL + DATES + EXTRA
FEATURES = CATEGORICAL + DATES + EXTRA + NUMERIC + MINDATE
# Row-wise columns read at load: all date columns' minimum and the author's mindate.
ROW_TIME, ROW_MINDATE = "StartTime_all", "mindate_row"
PARAMS = {'objective': "binary:logistic", 'eta': 0.06, 'max_depth': 7,
          'colsample_bytree': 0.81, 'min_child_weight': 3, 'base_score': 0.005}


def useful_date_features(columns: list[str]) -> list[str]:
    """l. 15–41: Id, every column of stations 24 and 25, the first column of every other."""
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


def _date_columns(ids: pd.Series) -> pd.DataFrame:
    folder = frame_cli.DATA_DIR / COMPETITION / "data"
    wanted = set(ids)
    parts = []
    useful = None
    for chunk in pd.read_csv(folder / "train_date.csv.zip", chunksize=READ_CHUNK, low_memory=False):
        if useful is None:
            useful = [c for c in useful_date_features(list(chunk.columns)) if c != 'Id']
        chunk = chunk[chunk['Id'].isin(wanted)]
        feats = np.setdiff1d(chunk.columns, ['Id'])
        part = chunk[['Id', *DATES]].copy()
        part[ROW_TIME] = chunk[feats].min(axis=1).to_numpy()
        part[ROW_MINDATE] = chunk[useful].min(axis=1).to_numpy()
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def _categorical_columns(ids: pd.Series) -> pd.DataFrame:
    folder = frame_cli.DATA_DIR / COMPETITION / "data"
    wanted = set(ids)
    parts = [
        chunk[chunk['Id'].isin(wanted)]
        for chunk in pd.read_csv(folder / "train_categorical.csv.zip", usecols=['Id', *CATEGORICAL],
                                 chunksize=READ_CHUNK, low_memory=False)
    ]
    return pd.concat(parts, ignore_index=True)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    side = _categorical_columns(frame['Id']).merge(_date_columns(frame['Id']), on='Id', how='outer')
    frame = frame.merge(side, on='Id', how='left')
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def _diffs(ids: pd.Series) -> tuple[pd.Series, pd.Series]:
    return (ids.diff().fillna(9999999).astype(int),
            ids.iloc[::-1].diff().fillna(9999999).astype(int))


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """l. 548–577 and 91–102 over the training part (first `first_part` rows) and the test rows."""

    def __init__(self, first_part: int = 0) -> None:
        self.first_part = first_part

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.reset_index(drop=True)
        n_train = self.first_part or len(X)
        n_test = len(X) - n_train
        # zip over the chunks of both date files stops with the shorter one (l. 554).
        reached = min(math.ceil(n_train / CHUNKSIZE), math.ceil(n_test / CHUNKSIZE)) * CHUNKSIZE
        position = np.r_[np.arange(n_train), np.arange(n_test)]
        tt = X[['Id']].copy()
        tt['StartTime'] = np.where(position < reached, X[ROW_TIME].to_numpy(), -1.0)
        tt['test_1'], tt['test_2'] = _diffs(tt['Id'])
        tt = tt.sort_values(by=['StartTime', 'Id'], ascending=True)
        tt['test_3'], tt['test_4'] = _diffs(tt['Id'])
        tt = tt.sort_index()

        md = pd.DataFrame({'Id': X['Id'], 'mindate': X[ROW_MINDATE]})
        md = md.sort_values(by=['mindate', 'Id'])
        md['mindate_id_diff'] = md.Id.diff()
        midr = np.full_like(md.mindate_id_diff.values, np.nan)
        midr[0:-1] = -md.mindate_id_diff.values[1:]
        md['mindate_id_diff_reverse'] = midr
        md = md.sort_index()

        out = X[['Id', *CATEGORICAL, *DATES]].copy()
        for c in EXTRA:
            out[c] = tt[c]
        for c in NUMERIC:
            out[c] = X[c]
        for c in MINDATE:
            out[c] = md[c]
        return out


def mcc(tp: float, tn: float, fp: float, fn: float) -> float:
    sup = tp * tn - fp * fn
    inf = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    if inf == 0:
        return 0
    return sup / np.sqrt(inf)


def eval_mcc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """l. 114–145 without the `show` branch, which only prints."""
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


def leave_one_out(visible: pd.DataFrame, data2: pd.DataFrame, column: str) -> np.ndarray:
    """l. 167–183 with useLOO False: the visible rows' mean Response per value of `column`."""
    means = visible.groupby(column)['Response'].mean()
    x = data2[column].map(means).astype(float)
    return x.fillna(x.mean()).to_numpy()


class BlindHalfXGB(ClassifierMixin, BaseEstimator):
    def __init__(self, random_state: int = 0, max_depth: int = 7, min_child_weight: int = 3) -> None:
        self.random_state = random_state
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight

    def fit(self, X: pd.DataFrame, y: Any) -> "BlindHalfXGB":
        self.classes_ = np.unique(y)
        data = X.reset_index(drop=True).assign(Response=np.asarray(y))
        self.visible_ = data[::2]
        blind = data[1::2].copy()
        for col in ENCODED:
            blind[col] = leave_one_out(self.visible_, blind, col)
        params = {**PARAMS, 'max_depth': self.max_depth, 'min_child_weight': self.min_child_weight,
                  'seed': self.random_state, 'nthread': N_JOBS}
        dtrain = xgb.DMatrix(blind[FEATURES], blind.Response)
        self.booster_ = xgb.train(params, dtrain, num_boost_round=60,
                                  evals=[(dtrain, 'train'), (dtrain, 'val')],
                                  early_stopping_rounds=20, custom_metric=mcc_eval,
                                  maximize=True, verbose_eval=False)
        self.limit_ = self.booster_.best_iteration + 1
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        test = X.reset_index(drop=True).copy()
        for col in ENCODED:
            test[col] = leave_one_out(self.visible_, test, col)
        positive = self.booster_.predict(xgb.DMatrix(test[FEATURES]), iteration_range=(0, self.limit_))
        return np.column_stack([1 - positive, positive])


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", BlindHalfXGB())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(features__first_part=len(train), **seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    model.fit(features.iloc[:len(train)], train[TARGET].to_numpy())
    probabilities = model.predict_proba(features.iloc[len(train):])[:, 1]
    metric = roc_auc_score(held[TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(train[TARGET].mean()))
    return RunResult(float(metric), held.index.to_numpy(), labels)
