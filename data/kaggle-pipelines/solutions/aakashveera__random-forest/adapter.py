"""CES adapter: Kaggle kernel aakashveera/random-forest (E70, 05.11.2026).

bosch-production-line-performance: whether a part fails quality control. The notebook's
random forest re-expressed as a scikit-learn Pipeline; the notebook is not executed.
Cell numbers are those of random-forest.ipynb.

  load     — the shared frame holds train_numeric only; the author also reads train_date
             (cells 2, 9–14, 19). Every date column of train_date is joined to the frame
             by Id at load, in file order; which of them are used is decided in fit, as the
             author does on the training file.
  features — fitted on the first 10000 training rows, as cell 2 reads train_date with
             nrows=10000 and cell 9 keeps, per station, the date column with the most
             non-empty values (pandas' sort by count, then drop_duplicates by station);
             `stations` is the sorted list of station names, lexicographic (S0, S1, S10, …).
             Transformed over the training and holdout rows together, training part first,
             as the author's cells 10–15 read train and test files into one table:
             start_station and end_station (cells 10–11): the author reads the chosen columns
             in file order and renames them positionally to the lexicographically sorted
             station names, so the k-th column in file order is named stations[k]; a row's
             start is the number in the name of its first non-empty column in that order, its
             end the last one, −1 for none (kept as written);
             mindate, maxdate, and min_time_station, max_time_station the station of the
             earliest and latest date (cells 13–14, idxmin/idxmax over the chosen columns);
             min_Id_rev and min_Id the differences of Id to the next and the previous row after
             sorting every row by mindate and Id (cell 15).
             The model sees, in the author's column order (cells 19–21, 33): the chosen date
             columns in file order, the 40 numeric columns of cell 8 in file order, mindate,
             maxdate, min_time_station, max_time_station, min_Id_rev, min_Id, start_station,
             end_station; gaps filled with 0 (cell 25).
  model    — cells 31–37: negatives shuffled and cut to 400000, positives added, shuffled
             again (pandas sample(frac=1), unseeded in the notebook, here seeded with the run
             seed, 01.11 a); train_test_split 70/30 stratified with the author's
             random_state=42; RandomForestClassifier(n_estimators=500, random_state) fitted on
             the 70 %.

Not carried over: displays (cells 3–5, 23–24, 46), the MCC helpers that nothing calls
(cells 26–28), the scores of the 30 % split (cells 39–41: classification report, MCC,
confusion matrix, recall, precision, precision-recall plot), the submission file and its
gzip (cells 43–45). The author submits predict() labels (cell 42); the metric is ROC AUC,
so the adapter returns predict_proba, and the decision is taken at the class share
(20.10/5).

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
pandas 3 raises in idxmin/idxmax on a row with no chosen date, where the author's pandas
returned NaN and the author's lambda then −1; that NaN is restored (49 rows of the frame).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).

Data: the competition's training frame as check-data built it (E65) with the date columns
of train_date.csv.zip for the same Ids, cached as <data_dir>/frame.parquet on first load.
"""

import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult
from kaggle_frame import cli as frame_cli

NAME = "aakashveera/random-forest"
COMPETITION = "bosch-production-line-performance"
TASK = "binary"
TARGET = "Response"
METRIC = "roc_auc"
MSS_COLUMNS = ("L1_S24_F1316", "L1_S25_F2877", "L1_S24_F1255")  # 20.10/4
# The forest lives inside the wrapper; mpfi moves its settings by name (PPS).
MODEL_PARAMS = ("n_estimators", "min_samples_leaf")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
CHUNKSIZE = 50000
DATE = re.compile(r"L\d+_S\d+_D\d+$")
NUM_FEATS = ['L3_S30_F3514', 'L0_S9_F200', 'L3_S29_F3430', 'L0_S11_F314',
             'L0_S0_F18', 'L3_S35_F3896', 'L0_S12_F350', 'L3_S36_F3918',
             'L0_S0_F20', 'L3_S30_F3684', 'L1_S24_F1632', 'L0_S2_F48',
             'L3_S29_F3345', 'L0_S18_F449', 'L0_S21_F497', 'L3_S29_F3433',
             'L3_S30_F3764', 'L0_S1_F24', 'L3_S30_F3554', 'L0_S11_F322',
             'L3_S30_F3564', 'L3_S29_F3327', 'L0_S2_F36', 'L0_S9_F180',
             'L3_S33_F3855', 'L0_S0_F4', 'L0_S21_F477', 'L0_S5_F114',
             'L0_S6_F122', 'L1_S24_F1122', 'L0_S9_F165', 'L0_S18_F439',
             'L1_S24_F1490', 'L0_S6_F132', 'L3_S29_F3379', 'L3_S29_F3336',
             'L0_S3_F80', 'L3_S30_F3749', 'L1_S24_F1763', 'L0_S10_F219']
DATE_ROWS = 10000


def _station_number(s: Any) -> int:
    return int(s.split('_')[1][1:]) if s is not np.nan else -1


class StationFeatures(BaseEstimator, TransformerMixin):
    """Cells 2, 9–15, 19–21, 25: date columns chosen on the training rows, features over all rows."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "StationFeatures":
        dates = [c for c in X.columns if DATE.match(str(c))]
        length = X.iloc[:DATE_ROWS][dates].count().rename_axis(None)
        date_cols = length.reset_index().sort_values(by=0, ascending=False)
        self.stations_ = sorted(date_cols['index'].str.split('_', expand=True)[1].unique().tolist())
        date_cols['station'] = date_cols['index'].str.split('_', expand=True)[1]
        self.date_cols_ = date_cols.drop_duplicates('station', keep='first')['index'].tolist()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        chosen = set(self.date_cols_)
        file_order = [c for c in X.columns if c in chosen]
        dates = X[file_order].reset_index(drop=True)
        n = len(dates)
        start = np.full(n, -1)
        end = np.full(n, -1)
        for k, s in enumerate(self.stations_):
            hit = (dates.iloc[:, k] >= 0).to_numpy()
            start[(start == -1) & hit] = int(s[1:])
            end[hit] = int(s[1:])
        mm = pd.DataFrame({'Id': X['Id'].to_numpy()})
        mm['mindate'] = dates.min(axis=1).values
        mm['maxdate'] = dates.max(axis=1).values
        # pandas 3 raises on a row with no date at all, where the author's pandas gave NaN
        # (and the author's lambda -1); the same NaN, as in the original's patch (20.10/7).
        dated = dates.notna().any(axis=1)
        mm['min_time_station'] = dates.fillna(np.inf).idxmin(axis=1).where(dated, np.nan).apply(_station_number)
        mm['max_time_station'] = dates.fillna(-np.inf).idxmax(axis=1).where(dated, np.nan).apply(_station_number)
        order = mm.sort_values(by=['mindate', 'Id'])
        mm['min_Id_rev'] = -order.Id.diff().shift(-1)
        mm['min_Id'] = order.Id.diff()
        used = set(NUM_FEATS)
        numeric = X[[c for c in X.columns if c in used]].reset_index(drop=True)
        features = pd.concat([dates, numeric, mm.drop(columns=['Id'])], axis=1)
        features['start_station'] = start
        features['end_station'] = end
        return features.fillna(value=0)


class UndersampledForest(ClassifierMixin, BaseEstimator):
    """Cells 31–37: negatives cut to 400000, shuffled, a 70 % stratified split, a forest on it."""

    def __init__(self, n_negatives: int = 400000, valid_size: float = 0.3, split_seed: int = 42,
                 n_estimators: int = 500, min_samples_leaf: int = 1, random_state: int = 0) -> None:
        self.n_negatives = n_negatives
        self.valid_size = valid_size
        self.split_seed = split_seed
        self.n_estimators = n_estimators
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "UndersampledForest":
        self.classes_ = np.unique(y)
        traindata = X.reset_index(drop=True).assign(Response=np.asarray(y))
        total = traindata[traindata['Response'] == 0].sample(
            frac=1, random_state=self.random_state).head(self.n_negatives)
        total = pd.concat([total, traindata[traindata['Response'] == 1]]).sample(
            frac=1, random_state=self.random_state)
        Xs, ys = total.drop(['Response'], axis=1), total['Response']
        X_train, _, y_train, _ = train_test_split(
            Xs, ys, test_size=self.valid_size, random_state=self.split_seed, stratify=ys)
        self.forest_ = RandomForestClassifier(
            n_estimators=self.n_estimators, min_samples_leaf=self.min_samples_leaf,
            n_jobs=N_JOBS, random_state=self.random_state)
        self.forest_.fit(X_train, y_train)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.forest_.predict_proba(X)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.forest_.predict(X)


def date_columns(ids: pd.Series) -> pd.DataFrame:
    """Every date column of train_date for the given Ids, in file order."""
    wanted = set(ids)
    path = frame_cli.DATA_DIR / COMPETITION / "data/train_date.csv.zip"
    parts = [chunk[chunk['Id'].isin(wanted)]
             for chunk in pd.read_csv(path, chunksize=CHUNKSIZE, low_memory=False)]
    table = pd.concat(parts).set_index('Id')
    return table.reindex(ids.to_numpy()).reset_index(drop=True)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    frame = pd.concat([frame, date_columns(frame['Id'])], axis=1)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", StationFeatures()), ("model", UndersampledForest())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    rows = np.r_[np.flatnonzero(~test), np.flatnonzero(test)]
    both = frame.iloc[rows].drop(columns=[TARGET])
    n_train = int((~test).sum())
    prepare.fit(both.iloc[:n_train])
    features = prepare.transform(both)
    y_train = frame[TARGET].to_numpy()[~test]
    model.fit(features.iloc[:n_train], y_train)
    probabilities = model.predict_proba(features.iloc[n_train:])[:, 1]
    metric = roc_auc_score(frame[TARGET].to_numpy()[test], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(y_train.mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
