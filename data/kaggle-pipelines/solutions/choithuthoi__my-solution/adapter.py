"""CES adapter: Kaggle kernel choithuthoi/my-solution (E70, 01.11.2026).

bosch-production-line-performance: whether a part fails quality control. The notebook's
model re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell numbers
are those of my-solution.ipynb.

  load     — the shared frame holds train_numeric only; the author also reads train_date
             (cells 1, 6, 7, 25), so every date column of train_date is joined to the
             frame by Id, in file order. They are the competition's own data for the
             same parts, not fitted to anything.
  features — over the training and test rows together, training part first, as the
             author concatenates train and test chunks (cells 1–14, 25–29):
             date_cols, one date column per station, the one with the most values in
             the first 10000 rows of the training file (cell 1); per station an
             indicator that the part passed it, the first and the last station and the
             count of stations (cells 1, 3); from the first date column of each station
             and every column of S24 and S25 (cell 6) the earliest and latest date,
             their difference, the week phase, the stations of both (cell 7); the Id
             differences to the previous and the next row after sorting every row by
             earliest date and Id (cells 10–14). The model sees date_cols and the 25
             listed numeric columns (cell 20) in file order, then these features
             (cell 29); Id is dropped (cell 38).
  model    — the training rows split by position into a visible half (even rows) and a
             blind half (odd rows) (cells 32–33). Every date_cols and listed numeric
             column of the blind half and of the test rows is replaced by the mean
             Response of its value in the visible half, unseen values by the mean of
             the replaced column (LeaveOneOut with useLOO False, cells 35–36). xgb.train
             on the blind half only: binary:logistic, eta 0.02105, max_depth 28,
             colsample_bytree 0.999, subsample 0.999999, min_child_weight 3, base_score
             0.0044, seed 0, 52 rounds, early stopping after 20 on the author's best-MCC
             metric of the blind half itself (cells 15–17, 37–39), predicted with the
             best iteration (cell 42). The visible half trains nothing.

Not carried over: displays (cells 4, 5, 9, 21, 23), the MCC of the training predictions
(cell 40: it reads dvisibletrain.Response, which an xgboost DMatrix does not have, and
prints only), feature importance (cells 18, 41, 42), the submission at threshold 0.4
(cell 43), since the decision is taken at the class share (20.10/5), and the plot
(cell 44).

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
a row without any date takes -1 as its earliest and latest station, as the author's
pandas returned NaN from idxmin there (pandas 3 raises); the target means are merged on
the column only (pandas 3 refuses left_index together with on, which in the author's
pandas changed only the index of the result); early stopping takes the author's metric
as custom_metric, and the best iteration through iteration_range.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).

Data: the competition's training frame as check-data built it (E65) with the date
columns of train_date for its Ids, cached as <data_dir>/frame.parquet on first load.
"""

import gc
import os
import re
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

NAME = "choithuthoi/my-solution"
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
HEAD_ROWS = 10000
DATE = re.compile(r"L\d+_S\d+_D\d+")
NUM_FEATS = ['L3_S33_F3855', 'L3_S32_F3850', 'L3_S33_F3865', 'L1_S24_F1581', 'L3_S38_F3952',
             'L1_S24_F1672', 'L1_S24_F1632', 'L1_S24_F1846', 'L1_S24_F1844', 'L1_S24_F1609',
             'L1_S24_F1667', 'L1_S24_F1842', 'L0_S13_F356', 'L3_S29_F3342', 'L3_S29_F3407',
             'L3_S34_F3876', 'L0_S11_F302', 'L3_S29_F3461', 'L3_S30_F3494', 'L0_S3_F100',
             'L0_S1_F28', 'L0_S6_F122', 'L0_S0_F0', 'L0_S0_F20', 'L3_S30_F3704']
PARAMS = {'objective': "binary:logistic", 'eta': 0.02105, 'max_depth': 28, 'colsample_bytree': 0.999,
          'subsample': 0.999999, 'min_child_weight': 3, 'base_score': 0.0044, 'eval_metric': 'auc'}
NUM_ROUNDS = 52


def _idxmin(frame: pd.DataFrame) -> pd.Series:
    return frame.dropna(how='all').idxmin(axis=1).reindex(frame.index)


def _idxmax(frame: pd.DataFrame) -> pd.Series:
    return frame.dropna(how='all').idxmax(axis=1).reindex(frame.index)


def _station_number(s: Any) -> int:
    return int(s.split('_')[1][1:]) if s is not np.nan else -1


def _date_cols(head: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Cell 1: one date column per station, by count in the first rows of the training file."""
    date_cols = head.drop('Id', axis=1).count().reset_index().sort_values(by=0, ascending=False)
    date_cols['station'] = date_cols['index'].apply(lambda s: s.split('_')[1])
    date_cols = date_cols.drop_duplicates('station', keep='first')['index'].tolist()
    stations = list([f.split('_')[1] for f in date_cols])
    stations = sorted(stations, key=lambda x: int(x[1:]))
    return date_cols, stations


def _station_ohe(chunk: pd.DataFrame, stations: list[str]) -> pd.DataFrame:
    """Cells 1, 3; chunk holds Id and date_cols in file order."""
    chunk = chunk.copy()
    chunk.columns = ['Id'] + stations
    chunk['start_station'] = -1
    chunk['end_station'] = -1
    for s in stations:
        chunk[s] = 1 * (chunk[s] >= 0)
        id_not_null = chunk[chunk[s] == 1].Id
        chunk.loc[(chunk['start_station'] == -1) & (chunk.Id.isin(id_not_null)), 'start_station'] = int(s[1:])
        chunk.loc[chunk.Id.isin(id_not_null), 'end_station'] = int(s[1:])
    chunk['path_len'] = chunk[stations].sum(axis=1)
    return chunk


def _useful_date_features(columns: list[str]) -> list[str]:
    """Cell 6: Id, the first date column of each station and every column of S24 and S25."""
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


def _new_feats(chunk: pd.DataFrame) -> pd.DataFrame:
    """Cell 7."""
    features = list(chunk.columns)
    features.remove('Id')
    week_duration = 1679
    df_mindate_chunk = chunk[['Id']].copy()
    df_mindate_chunk['mindate'] = chunk[features].min(axis=1).values
    df_mindate_chunk['maxdate'] = chunk[features].max(axis=1).values
    df_mindate_chunk['duration'] = df_mindate_chunk['maxdate'] - df_mindate_chunk['mindate']
    df_mindate_chunk['part_week'] = ((df_mindate_chunk['mindate'].values * 100) % week_duration).astype(np.int64)
    df_mindate_chunk['min_time_station'] = _idxmin(chunk[features]).apply(_station_number)
    df_mindate_chunk['max_time_station'] = _idxmax(chunk[features]).apply(_station_number)
    return df_mindate_chunk


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 1–14 and 25–29 over every row; `first_part` rows are the training file."""

    def __init__(self, first_part: int = 0) -> None:
        self.first_part = first_part

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.reset_index(drop=True)
        date_all = [c for c in X.columns if DATE.fullmatch(c)]
        head = X[['Id'] + date_all].iloc[:min(HEAD_ROWS, self.first_part or len(X))]
        date_cols, stations = _date_cols(head)
        in_file_order = [c for c in date_all if c in set(date_cols)]
        station_ohe = _station_ohe(X[['Id'] + in_file_order], stations)
        new_features = _new_feats(X[_useful_date_features(['Id'] + date_all)])
        new_features.sort_values(by=['mindate', 'Id'], inplace=True)
        new_features['mindate_id_diff'] = new_features.Id.diff()
        midr = np.full_like(new_features.mindate_id_diff.values, np.nan)
        midr[0:-1] = -new_features.mindate_id_diff.values[1:]
        new_features['mindate_id_diff_reverse'] = midr
        numeric = [c for c in X.columns if c in NUM_FEATS]
        data = X[['Id'] + in_file_order + numeric]
        data = data.merge(new_features, on='Id')
        data = data.merge(station_ohe, on='Id')
        gc.collect()
        return data


def LeaveOneOut(data1: pd.DataFrame, data2: pd.DataFrame, columnName: str, useLOO: bool = False) -> pd.Series:
    """Cell 35, merged on the column only (20.10/7)."""
    grpOutcomes = data1.groupby(columnName)['Response'].mean().reset_index()
    grpCount = data1.groupby(columnName)['Response'].count().reset_index()
    grpOutcomes['cnt'] = grpCount.Response
    if useLOO:
        grpOutcomes = grpOutcomes[grpOutcomes.cnt > 1]
    grpOutcomes.drop('cnt', inplace=True, axis=1)
    outcomes = data2['Response'].values
    x = pd.merge(data2[[columnName, 'Response']], grpOutcomes,
                 suffixes=('x_', ''),
                 how='left',
                 on=columnName)['Response']
    if useLOO:
        x = ((x * x.shape[0]) - outcomes) / (x.shape[0] - 1)
    return x.fillna(x.mean())


def mcc(tp: float, tn: float, fp: float, fn: float) -> float:
    sup = tp * tn - fp * fn
    inf = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    if inf == 0:
        return 0
    return sup / np.sqrt(inf)


def eval_mcc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Cell 16, without the show branch."""
    idx = np.argsort(y_prob)
    y_true_sort = y_true[idx]
    n = y_true.shape[0]
    nump = 1.0 * np.sum(y_true)
    numn = n - nump
    tp = nump
    tn = 0.0
    fp = numn
    fn = 0.0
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
    y_true = dtrain.get_label()
    return 'MCC', eval_mcc(y_true, y_prob)


class HalfTargetMeansXGB(ClassifierMixin, BaseEstimator):
    """Cells 31–42: target means of the visible half, XGBoost on the blind half."""

    def __init__(self, random_state: int = 0, max_depth: int = 28, min_child_weight: int = 3) -> None:
        self.random_state = random_state
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight

    def _encoded(self, X: pd.DataFrame) -> list[str]:
        return [c for c in X.columns if DATE.fullmatch(c) or c in NUM_FEATS]

    def fit(self, X: pd.DataFrame, y: Any) -> "HalfTargetMeansXGB":
        self.classes_ = np.unique(y)
        traindata = X.reset_index(drop=True).copy()
        traindata['Response'] = np.asarray(y)
        visibletraindata = traindata[::2]
        blindtraindata = traindata[1::2]
        self.encoded_ = self._encoded(X)
        for col in self.encoded_:
            blindtraindata.loc[:, col] = LeaveOneOut(visibletraindata, blindtraindata, col, False).values
        self.visible_ = visibletraindata[self.encoded_ + ['Response']].copy()
        features = list(blindtraindata.columns)
        features.remove('Response')
        features.remove('Id')
        self.features_ = features
        params = {**PARAMS, 'seed': self.random_state, 'max_depth': self.max_depth,
                  'min_child_weight': self.min_child_weight, 'nthread': N_JOBS}
        dvisibletrain = xgb.DMatrix(blindtraindata[features], blindtraindata.Response)
        watchlist = [(dvisibletrain, 'train'), (dvisibletrain, 'val')]
        self.booster_ = xgb.train(params, dvisibletrain, num_boost_round=NUM_ROUNDS, evals=watchlist,
                                  early_stopping_rounds=20, custom_metric=mcc_eval, maximize=True,
                                  verbose_eval=False)
        self.limit_ = self.booster_.best_iteration + 1
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        testdata = X.reset_index(drop=True).copy()
        testdata['Response'] = 0
        for col in self.encoded_:
            testdata.loc[:, col] = LeaveOneOut(self.visible_, testdata, col, False).values
        positive = self.booster_.predict(xgb.DMatrix(testdata[self.features_]),
                                         iteration_range=(0, self.limit_))
        return np.column_stack([1 - positive, positive])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


def _dates_for(ids: pd.Series) -> pd.DataFrame:
    wanted = set(ids)
    path = frame_cli.DATA_DIR / COMPETITION / "data/train_date.csv.zip"
    parts = [chunk[chunk['Id'].isin(wanted)] for chunk in pd.read_csv(path, chunksize=CHUNKSIZE)]
    return pd.concat(parts).set_index('Id').reindex(ids.to_numpy())


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    dates = _dates_for(frame['Id'])
    frame = pd.concat([frame, dates.reset_index(drop=True)], axis=1)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", HalfTargetMeansXGB())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    n_train = int((~test).sum())
    if "features" in pipeline.named_steps:
        pipeline.set_params(features__first_part=n_train)
    order = np.concatenate([np.flatnonzero(~test), np.flatnonzero(test)])
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(frame.iloc[order].drop(columns=[TARGET]))
    y_train = frame[TARGET].to_numpy()[~test]
    model.fit(features.iloc[:n_train], y_train)
    probabilities = model.predict_proba(features.iloc[n_train:])[:, 1]
    y_held = frame[TARGET].to_numpy()[test]
    metric = roc_auc_score(y_held, probabilities)
    labels = kaggle.labels_at_share(probabilities, float(y_train.mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
