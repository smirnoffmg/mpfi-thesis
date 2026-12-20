"""CES adapter: Kaggle kernel kagglemrboo/newscr (E70, 05.11.2026).

bosch-production-line-performance: whether a part fails quality control. The kernel's
script re-expressed as a scikit-learn Pipeline; the script itself is not executed. Line
numbers are those of original/newscr.py.

  load     — the shared frame holds train_numeric only (as in the accepted dainq1594);
             the author also reads train_date and train_categorical. Everything he takes
             from them depends on the part's own row alone, so it is read once for the
             frame's Ids and kept as frame columns: StartTime and FinishTime, the earliest
             and latest of all date columns (l. 409–428); mindate, the earliest of the
             date columns that get_date_features keeps — Id, every S24/S25 column and the
             first column of each other station (l. 15–43, 45–89); the six listed date
             columns and the seven listed categorical columns (l. 197–205).
  zip      — the author pairs training and test date chunks of 35000 rows with zip (l. 409),
             so only the rows of those pairs get StartTime, FinishTime and Duration; the other
             rows of the longer file keep -1 (l. 401–406). Transferred as written (05.11 v):
             on Kaggle's near-equal files every row has its times, on our holdout the single
             test chunk stops the loop after the first 35000 training rows.
  ex       — over the training and test rows together, training part first (l. 439–452):
             Duration = FinishTime − StartTime; test_1, test_2 the differences of Id to the
             previous and the next row in that order, test_3, test_4 the same after sorting by
             StartTime and Id; gaps take 9999999.
  mindate  — over training then test rows sorted by mindate and Id (l. 91–103):
             mindate_id_diff, the difference of Id to the previous row, and
             mindate_id_diff_reverse, minus the difference to the next row.
  encode   — the training rows split by position into even ("visible") and odd ("blind")
             rows (l. 285–286); each categorical, date and ex column of the blind rows and
             of the test rows replaced by the mean Response of the visible rows with the
             same value, unseen values and gaps by the mean of the encoded column in the
             same part (LeaveOneOut with useLOO=False, l. 167–183, 288–295); the test part
             is filled with its own mean.
  model    — xgb.train (binary:logistic, eta 0.06, max_depth 7, colsample_bytree 0.82,
             min_child_weight 3, base_score 0.005, lambda 5, seed 0) on the blind rows only,
             up to 50 rounds with early stopping after 20 on the author's MCC of the blind
             rows themselves (watchlist train and val are the same matrix, l. 315–351),
             prediction with the best iteration + 1 trees (l. 352, 368). Features in the
             order the author's merges give: categorical, date, ex columns in file order,
             the 15 numeric columns in file order, the three mindate columns.

The author writes three submissions, the same probabilities cut at 0.2, 0.25 and 0.3
(l. 384–386); by 21.10/1 the last is carried over, and since all three are labels of
one probability, the adapter returns that probability's labels at the class share.

Not carried over: the MCC search on the training predictions (l. 354–359) and the sum
over one fold of training predictions (l. 364–367); neither reaches the submission.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).

Data: the competition's training frame as check-data built it (E65) plus the date and
categorical columns above, cached as <data_dir>/frame.parquet on first load.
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

NAME = "kagglemrboo/newscr"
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
AUTHOR_CHUNKSIZE = 35000
CAT_COLS = ['L1_S24_F1559', 'L3_S32_F3851', 'L1_S24_F1827', 'L1_S24_F1582', 'L3_S32_F3854',
            'L1_S24_F1510', 'L1_S24_F1525']
DATE_COLS = ['L3_S30_D3496', 'L3_S30_D3506', 'L3_S30_D3501', 'L3_S30_D3516', 'L3_S30_D3511',
             'L3_S33_D3856']
EX_COLS = ['StartTime', 'FinishTime', 'Duration', 'test_1', 'test_2', 'test_3', 'test_4']
NUM_COLS = ['L0_S0_F20', 'L3_S30_F3759', 'L3_S30_F3749', 'L0_S0_F0', 'L0_S0_F16',
            'L1_S24_F1846', 'L3_S32_F3850', 'L1_S24_F1695', 'L1_S24_F1632', 'L3_S33_F3855',
            'L1_S24_F1604', 'L3_S29_F3407', 'L3_S33_F3865', 'L3_S38_F3952', 'L1_S24_F1723']
MINDATE_COLS = ['mindate', 'mindate_id_diff', 'mindate_id_diff_reverse']
PARAMS = {'objective': "binary:logistic", 'eta': 0.06, 'colsample_bytree': 0.82,
          'base_score': 0.005, 'silent': True, 'lambda': 5}


def useful_date_features(columns: list[str]) -> list[str]:
    """Lines 15–41: Id, every S24/S25 column and the first column of each other station."""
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


def in_file_order(columns: list[str], wanted: list[str]) -> list[str]:
    """read_csv(usecols=...) returns columns in file order, not in the order listed."""
    return [c for c in columns if c in wanted]


def rows_in_zip(n_train: int, n_test: int) -> int:
    """Line 409: zip stops at the shorter file's last chunk; the rows of each part it covers."""
    return min(-(-n_train // AUTHOR_CHUNKSIZE), -(-n_test // AUTHOR_CHUNKSIZE)) * AUTHOR_CHUNKSIZE


def leave_one_out(data1: pd.DataFrame, data2: pd.DataFrame, column_name: str) -> pd.Series:
    """Lines 167–183 with useLOO=False; left_index dropped as in the original (20.10/7)."""
    grp_outcomes = data1.groupby(column_name)['Response'].mean().reset_index()
    x = pd.merge(data2[[column_name, 'Response']], grp_outcomes,
                 suffixes=('x_', ''), how='left', on=column_name)['Response']
    return x.fillna(x.mean())


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Lines 278–299 and 439–452 over every row; the first `first_part` rows are training.

    Returns the encoded features of the odd training rows, then of the test rows.
    """

    def __init__(self, first_part: int = 0) -> None:
        self.first_part = first_part

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.reset_index(drop=True)
        cut = self.first_part or len(X)
        tt = X[['Id', 'StartTime', 'FinishTime']].copy()
        tt['Duration'] = tt['FinishTime'] - tt['StartTime']
        covered = rows_in_zip(cut, len(X) - cut)
        positions = np.arange(len(X))
        beyond_zip = (positions >= covered) & (positions < cut) | (positions >= cut + covered)
        tt.loc[beyond_zip, ['StartTime', 'FinishTime', 'Duration']] = -1.0
        tt = tt.reset_index(drop=False)
        tt['test_1'] = tt['Id'].diff().fillna(9999999).astype(int)
        tt['test_2'] = tt['Id'].iloc[::-1].diff().fillna(9999999).astype(int)
        tt = tt.sort_values(by=['StartTime', 'Id'], ascending=True)
        tt['test_3'] = tt['Id'].diff().fillna(9999999).astype(int)
        tt['test_4'] = tt['Id'].iloc[::-1].diff().fillna(9999999).astype(int)
        tt = tt.sort_values(by=['index']).drop(['index'], axis=1)

        md = X[['Id', 'mindate']].copy()
        md = md.sort_values(by=['mindate', 'Id'])
        md['mindate_id_diff'] = md.Id.diff()
        midr = np.full_like(md.mindate_id_diff.values, np.nan)
        midr[0:-1] = -md.mindate_id_diff.values[1:]
        md['mindate_id_diff_reverse'] = midr

        cats = in_file_order(list(X.columns), CAT_COLS)
        dates = in_file_order(list(X.columns), DATE_COLS)
        nums = in_file_order(list(X.columns), NUM_COLS)
        data = pd.concat([X[['Id', *cats, *dates]], tt[EX_COLS], X[[*nums, TARGET]]], axis=1)
        data = data.merge(md, on='Id')
        train, test = data.iloc[:cut], data.iloc[cut:].copy()
        test['Response'] = 0
        visible, blind = train.iloc[::2], train.iloc[1::2].copy()
        for col in [*cats, *dates, *EX_COLS]:
            blind[col] = leave_one_out(visible, blind, col).values
            test[col] = leave_one_out(visible, test, col).values
        features = [c for c in data.columns if c not in ('Id', TARGET)]
        return pd.concat([blind[features], test[features]])


def mcc(tp: float, tn: float, fp: float, fn: float) -> float:
    sup = tp * tn - fp * fn
    inf = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    if inf == 0:
        return 0
    return sup / np.sqrt(inf)


def eval_mcc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Lines 114–144 without show: the best MCC over every cut of the sorted scores."""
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


class EarlyStoppedXGB(ClassifierMixin, BaseEstimator):
    """Lines 315–368: one fold, stopping on the MCC of the rows it is trained on."""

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
        dtrain = xgb.DMatrix(X, y)
        self.booster_ = xgb.train(params, dtrain, num_boost_round=self.num_rounds,
                                  evals=[(dtrain, 'train'), (dtrain, 'val')],
                                  early_stopping_rounds=self.stopping_rounds,
                                  custom_metric=mcc_eval, maximize=True, verbose_eval=False)
        self.limit_ = self.booster_.best_iteration + 1
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        positive = self.booster_.predict(xgb.DMatrix(X), iteration_range=(0, self.limit_))
        return np.column_stack([1 - positive, positive])


def _date_columns(ids: pd.Series) -> pd.DataFrame:
    path = frame_cli.DATA_DIR / COMPETITION / "data/train_date.csv.zip"
    wanted = set(ids)
    parts = []
    useful = None
    for chunk in pd.read_csv(path, chunksize=CHUNKSIZE, low_memory=False):
        if useful is None:
            useful = [c for c in useful_date_features(list(chunk.columns)) if c != 'Id']
            keep = in_file_order(list(chunk.columns), DATE_COLS)
        chunk = chunk[chunk['Id'].isin(wanted)]
        feats = np.setdiff1d(chunk.columns, ['Id'])
        part = chunk[['Id', *keep]].copy()
        part['StartTime'] = chunk[feats].min(axis=1).values
        part['FinishTime'] = chunk[feats].max(axis=1).values
        part['mindate'] = chunk[useful].min(axis=1).values
        parts.append(part)
    return pd.concat(parts).set_index('Id').reindex(ids.to_numpy())


def _categorical_columns(ids: pd.Series) -> pd.DataFrame:
    path = frame_cli.DATA_DIR / COMPETITION / "data/train_categorical.csv.zip"
    wanted = set(ids)
    parts = [chunk[chunk['Id'].isin(wanted)]
             for chunk in pd.read_csv(path, usecols=['Id', *CAT_COLS], chunksize=CHUNKSIZE,
                                      low_memory=False)]
    return pd.concat(parts).set_index('Id').reindex(ids.to_numpy())


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cats = _categorical_columns(frame['Id'])
    dates = _date_columns(frame['Id'])
    for column in cats.columns:
        frame[column] = cats[column].to_numpy()
    for column in dates.columns:
        frame[column] = dates[column].to_numpy()
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", EarlyStoppedXGB())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    if "features" in pipeline.named_steps:
        pipeline.set_params(features__first_part=len(train))
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held.assign(**{TARGET: 0})]))
    blind_y = train[TARGET].to_numpy()[1::2]
    model.fit(features.iloc[:len(blind_y)], blind_y)
    probabilities = model.predict_proba(features.iloc[len(blind_y):])[:, 1]
    metric = roc_auc_score(held[TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(train[TARGET].mean()))
    return RunResult(float(metric), held.index.to_numpy(), labels)
