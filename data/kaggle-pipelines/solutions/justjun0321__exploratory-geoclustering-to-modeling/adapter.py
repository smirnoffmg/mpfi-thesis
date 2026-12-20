"""CES adapter: Kaggle kernel justjun0321/exploratory-geoclustering-to-modeling (E70, 01.11.2026).

new-york-city-taxi-fare-prediction: the fare of a taxi ride. The notebook's random
forest on calendar and k-means location clusters re-expressed as an imblearn Pipeline;
the notebook is not executed. Cell numbers are those of
exploratory-geoclustering-to-modeling.ipynb.

  features — row by row, on training and holdout rows alike (cells 9, 20, 27–36):
             longitude_diff and latitude_diff (dropoff − pickup); year, month (the
             two-character text) and hour cut from the pickup_datetime string; the
             weekday of the pickup date; holidat_or_not, 1 if the date is a US federal
             holiday of 2009–2015; key and pickup_datetime dropped. Column order is the
             author's.
  cleaning — training rows only, so the fare is at hand (cells 7, 11, 14–23): fare in
             (0, 35), pickup and dropoff longitude in (−74.5, −72.5) and latitude in
             (40, 42), longitude_diff in (−0.9, 0.5), latitude_diff in (−0.7, 0.3),
             passenger_count in (0, 6]; strict where the author is. A missing value
             fails every test, as in the author's .loc filters.
  clusters — KMeans(5) on pickup and KMeans(8) on dropoff longitude/latitude, fitted on
             the cleaned training rows (cells 47, 49), each row's labels one-hot with the
             first dropped (cells 48, 50, 54–55); the label columns themselves are
             dropped (cells 51, 63).
  calendar — month, hour and day_of_week one-hot with the first dropped (cell 58).
  split    — the author's train_test_split(test_size 0.3, random_state 42) of the
             cleaned rows (cell 64); the forest is fitted on the 70 % only, and that
             forest writes the submission (cell 68); the 30 % only feed the printed RMSE
             (cell 66).
  model    — RandomForestRegressor(n_estimators 30, min_samples_split 5,
             min_samples_leaf 3, random_state 21) (cell 65).

Seeds: the author seeds the split (42) and the forest (21) but not the two KMeans; by
the decision of 01.11 (a) the run's model seed goes to the forest and to both KMeans
(at model seed 21 the forest is the author's), and the split keeps the author's 42.
KMeans keeps the author's call, KMeans(n_clusters=k), so today's defaults (k-means++,
n_init "auto") apply in the adapter as in the E71 run of the original (20.10/7).

Where the author's code and a holdout differ from the competition's test.csv:
  * one-hot columns are fixed on the training rows; the author encodes train and test
    apart, which gives the same columns whenever the test has every category (it does
    on the shared holdout), and a holdout value unseen in training gets zeros.
  * one holdout row (82195) has no dropoff coordinates, which the competition's test
    never has; KMeans cannot place a missing point, so the clustering input takes 0 for
    a missing coordinate, the value 1 966 of the frame's 100 000 rows carry. The
    forest still sees the gap in the raw columns (scikit-learn sends it down the larger
    child). The same patch is applied to the original (original-env/patches.md).

Not carried over: tables, shapes and plots (cells 3–5, 8, 10, 12, 15, 19, 22, 24–25,
35, 37, 39–40, 52, 56–57, 59, 62, 67), the elbow plots of scipy's kmeans on a scaled
50 000-row sample (cells 41–46), whose result the author reads by eye and which no
later cell uses, the printed RMSE on the author's 30 % (cell 66) and the submission
file (cell 68). The author reads the first 5 000 000 rows of train.csv; here the
competition frame of `check-data`.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
RMSE (the competition's), predictions are fares.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from imblearn import FunctionSampler
from imblearn.pipeline import Pipeline
from pandas.tseries.holiday import USFederalHolidayCalendar
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import FunctionTransformer

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "justjun0321/exploratory-geoclustering-to-modeling"
COMPETITION = "new-york-city-taxi-fare-prediction"
TASK = "regression"
TARGET = "fare_amount"
METRIC = "rmse"
MSS_COLUMNS = ("pickup_datetime", "dropoff_longitude", "dropoff_latitude")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED
AUTHOR_SPLIT_SEED = 42

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
HOLIDAYS = USFederalHolidayCalendar().holidays(start='2009-01-01', end='2015-12-31')
PICKUP = ['pickup_longitude', 'pickup_latitude']
DROPOFF = ['dropoff_longitude', 'dropoff_latitude']
CALENDAR = ['month', 'hour', 'day_of_week']


def add_features(X: pd.DataFrame) -> pd.DataFrame:
    """Cells 20 and 27–36."""
    df = X.copy()
    df['longitude_diff'] = df['dropoff_longitude'] - df['pickup_longitude']
    df['latitude_diff'] = df['dropoff_latitude'] - df['pickup_latitude']
    stamp = df['pickup_datetime']
    df['year'] = stamp.str[:4].astype('int')
    df['month'] = stamp.str[5:7]
    df['hour'] = stamp.str[11:13].astype('int')
    date = pd.to_datetime(stamp.str[:10], format='%Y-%m-%d')
    df['day_of_week'] = date.dt.weekday.astype('int64')
    df['holidat_or_not'] = date.isin(HOLIDAYS).astype('int64')
    return df.drop(columns=['key', 'pickup_datetime'])


def author_cleaning(X: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    """Cells 7, 11, 14–23 on the training rows."""
    kept = ((y > 0) & (y < 35)
            & (X.pickup_longitude < -72.5) & (X.pickup_longitude > -74.5)
            & (X.pickup_latitude < 42) & (X.pickup_latitude > 40)
            & (X.dropoff_longitude < -72.5) & (X.dropoff_longitude > -74.5)
            & (X.dropoff_latitude < 42) & (X.dropoff_latitude > 40)
            & (X.longitude_diff > -0.9) & (X.longitude_diff < 0.5)
            & (X.latitude_diff > -0.7) & (X.latitude_diff < 0.3)
            & (X.passenger_count > 0) & (X.passenger_count <= 6))
    return X.loc[kept], y.loc[kept]


def author_split(X: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    """Cell 64: the forest sees the author's 70 %."""
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.3, random_state=AUTHOR_SPLIT_SEED)
    return X_train, y_train


def _one_hot(labels: np.ndarray, k: int, prefix: str, index: pd.Index) -> pd.DataFrame:
    codes = pd.Series(pd.Categorical(labels, categories=range(k)), index=index)
    return pd.get_dummies(codes, prefix=prefix, drop_first=True)


class GeoClusters(BaseEstimator, TransformerMixin):
    """Cells 47–55 and 63: k-means labels of pickup and dropoff, one-hot."""

    def __init__(self, n_pickup: int = 5, n_dropoff: int = 8, random_state: int | None = None) -> None:
        self.n_pickup = n_pickup
        self.n_dropoff = n_dropoff
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any = None) -> "GeoClusters":
        self.pickup_ = KMeans(n_clusters=self.n_pickup, random_state=self.random_state).fit(X[PICKUP])
        self.dropoff_ = KMeans(n_clusters=self.n_dropoff, random_state=self.random_state).fit(X[DROPOFF])
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        pickup = self.pickup_.predict(X[PICKUP].fillna(0))
        dropoff = self.dropoff_.predict(X[DROPOFF].fillna(0))
        return pd.concat([X, _one_hot(pickup, self.n_pickup, 'pickup_cluster', X.index),
                          _one_hot(dropoff, self.n_dropoff, 'dropoff_cluster', X.index)], axis=1)


class CalendarDummies(BaseEstimator, TransformerMixin):
    """Cell 58, with the categories of the training rows."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "CalendarDummies":
        self.categories_ = {c: sorted(X[c].unique()) for c in CALENDAR}
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        for column, categories in self.categories_.items():
            df[column] = pd.Categorical(df[column], categories=categories)
        return pd.get_dummies(df, columns=CALENDAR, drop_first=True)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    forest = RandomForestRegressor(n_estimators=30, min_samples_split=5, min_samples_leaf=3,
                                   random_state=21, n_jobs=N_JOBS)
    return Pipeline([
        ("features", FunctionTransformer(add_features)),
        ("cleaning", FunctionSampler(func=author_cleaning, validate=False)),
        ("clusters", GeoClusters()),
        ("calendar", CalendarDummies()),
        ("split", FunctionSampler(func=author_split, validate=False)),
        ("model", forest),
    ])


def rmse(y: Any, y0: Any) -> float:
    return float(np.sqrt(np.mean((np.asarray(y0, dtype=float) - np.asarray(y, dtype=float)) ** 2)))


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    predicted = pipeline.predict(features.loc[test])
    return RunResult(rmse(frame.loc[test, TARGET], predicted), frame.index[test].to_numpy(), predicted)
