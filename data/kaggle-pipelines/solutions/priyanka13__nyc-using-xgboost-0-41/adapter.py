"""CES adapter: Kaggle kernel priyanka13/nyc-using-xgboost-0-41 (E70, 01.11.2026).

nyc-taxi-trip-duration: the duration of a taxi trip in seconds, scored by RMSLE. The
notebook's XGBoost model re-expressed as a scikit-learn Pipeline; the notebook is not
executed. Cell numbers are those of nyc-using-xgboost-0-41.ipynb.

  rows     — training rows only, as the author filters train and never test (`author_rows`,
             applied in `run` before fitting): trip_duration within two standard
             deviations (np.std, ddof 0) of its mean (cell 5), then pickup and dropoff
             inside the box longitude −74.03…−73.75, latitude 40.63…40.85 (cell 7).
  features — MiniBatchKMeans (50 clusters, batch 10 000) fitted on the pickup and dropoff
             points of the training rows, stacked, in the order of a permutation of their
             positions cut at 500 000 (cells 8–9); pickup_id and dropoff_id are the clusters
             of each row (cells 10–11); pickup_datetime parsed (cell 12); haversine distance
             in km by the `haversine` package, row by row (cell 15); weekday, hour and month
             of the pickup (cells 18–19); store_and_fwd_flag mapped N → 1, Y → 0 (cells
             21–22); the nine columns of cell 23 in their order.
  model    — XGBRegressor (200 trees, learning rate 0.05, other settings default; cell 25)
             on log(trip_duration + 1) (cell 6), trained on the rows left after two
             train_test_split with random_state 420: a fifth set aside (the author scores
             MAE on it, cell 26, and never trains on it), then a tenth of the rest for early
             stopping after 10 rounds without gain (cells 24–25); predicted at the best
             iteration and returned as exp(p) − 1 (cells 25, 27–28).

Seeds: the author seeds only the two splits (420). The permutation (cell 9) draws from
numpy's global generator and MiniBatchKMeans has no seed, so the original is not
repeatable; here both take the model seed. Model seed s gives both splits 420 + s, the
permutation and MiniBatchKMeans s, and XGBoost s; s = 0 is the author's splits and
xgboost's default seed.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
xgboost takes early stopping on the estimator and predicts at the best iteration, as
`ntree_limit=best_ntree_limit` did; MiniBatchKMeans runs with today's n_init. Settings
the author left unset take today's defaults in both; drift is not a transfer error.

Not carried over: the external tables of cell 1 — NYC_2016Holidays.csv, KNYC_Metars.csv
and the Central Park weather — are read, and the METAR weather cleaned (cells 13–14), but
no feature of cell 23 uses them (their merge, cells 3 and 20, is commented out); isweekend
(cells 21–22) and pickup_day (cell 18; cell 19 sets the test's from the training table)
are computed and not used; the imports of matplotlib, RandomForestRegressor and
tensorflow (cell 0), the MAE print (cell 26), the submission (cell 29), and the
commented-out network and xgb.train code (cells 31–39). dropoff_datetime is not in the
frame: the competition's test has no such column (12.10/12), and no feature uses it.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), RMSLE and
predicted durations on it.

Data: the competition's training frame as check-data built it (E65, 100 000 rows), cached
as <data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from haversine import haversine
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import mean_squared_log_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "priyanka13/nyc-using-xgboost-0-41"
COMPETITION = "nyc-taxi-trip-duration"
TASK = "regression"
TARGET = "trip_duration"
METRIC = "rmsle"
MSS_COLUMNS = ("pickup_longitude", "dropoff_latitude", "pickup_latitude")  # 20.10/4
# The XGBoost settings live inside the early-stopping wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("n_estimators", "learning_rate")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
FEATURE_COLS = ['vendor_id', 'passenger_count', 'pickup_id', 'dropoff_id', 'pickup_weekday',
                'pickup_hour', 'pickup_month', 'store_and_fwd_flag', 'distance']
PICKUP = ['pickup_latitude', 'pickup_longitude']
DROPOFF = ['dropoff_latitude', 'dropoff_longitude']


def author_rows(ds: pd.DataFrame) -> pd.DataFrame:
    """Cells 5 and 7: the training rows the author keeps."""
    me = np.mean(ds[TARGET])
    st = np.std(ds[TARGET])
    ds = ds[ds[TARGET] <= me + 2 * st]
    ds = ds[ds[TARGET] >= me - 2 * st]
    ds = ds[ds['pickup_longitude'] <= -73.75]
    ds = ds[ds['pickup_longitude'] >= -74.03]
    ds = ds[ds['pickup_latitude'] <= 40.85]
    ds = ds[ds['pickup_latitude'] >= 40.63]
    ds = ds[ds['dropoff_longitude'] <= -73.75]
    ds = ds[ds['dropoff_longitude'] >= -74.03]
    ds = ds[ds['dropoff_latitude'] <= 40.85]
    ds = ds[ds['dropoff_latitude'] >= 40.63]
    return ds


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 8–23: clusters fitted on the training points, distance, time, flag."""

    def __init__(self, n_clusters: int = 50, random_state: int = 0) -> None:
        self.n_clusters = n_clusters
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        coords = np.vstack((X[PICKUP].values, X[DROPOFF].values))
        sample_ind = np.random.RandomState(self.random_state).permutation(len(coords))[:500000]
        self.kmeans_ = MiniBatchKMeans(n_clusters=self.n_clusters, batch_size=10000,
                                       random_state=self.random_state).fit(coords[sample_ind])
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        df['pickup_id'] = self.kmeans_.predict(df[PICKUP])
        df['dropoff_id'] = self.kmeans_.predict(df[DROPOFF])
        df['pickup_datetime'] = pd.to_datetime(df['pickup_datetime'])
        df['distance'] = df.apply(lambda x: haversine((x['pickup_latitude'], x['pickup_longitude']),
                                                      (x['dropoff_latitude'], x['dropoff_longitude'])),
                                  axis=1)
        df['pickup_weekday'] = df['pickup_datetime'].dt.weekday
        df['pickup_hour'] = df['pickup_datetime'].dt.hour
        df['pickup_month'] = df['pickup_datetime'].dt.month
        df['store_and_fwd_flag'] = df['store_and_fwd_flag'].map({'N': 1, 'Y': 0})
        return df[FEATURE_COLS]


class EarlyStoppedXGB(RegressorMixin, BaseEstimator):
    """Cells 6, 24–25, 27–28: log target, two splits, early stopping on the second."""

    def __init__(self, n_estimators: int = 200, learning_rate: float = 0.05,
                 stopping_rounds: int = 10, split_seed: int = 420, random_state: int = 0) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.stopping_rounds = stopping_rounds
        self.split_seed = split_seed
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "EarlyStoppedXGB":
        Y = (pd.Series(np.asarray(y), index=X.index) + 1).apply(np.log)
        seed = self.split_seed + self.random_state
        X_train, _, Y_train, _ = train_test_split(X, Y, test_size=0.2, random_state=seed)
        X_train, X_Val, Y_train, Y_Val = train_test_split(X_train, Y_train, test_size=0.1,
                                                          random_state=seed)
        self.model_ = XGBRegressor(n_estimators=self.n_estimators, learning_rate=self.learning_rate,
                                   early_stopping_rounds=self.stopping_rounds,
                                   random_state=self.random_state, n_jobs=N_JOBS)
        self.model_.fit(X_train, Y_train, eval_set=[(X_Val, Y_Val)], verbose=False)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.exp(self.model_.predict(X)) - 1


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", EarlyStoppedXGB())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = author_rows(frame.loc[~test]), frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    pipeline.fit(train.drop(columns=[TARGET]), train[TARGET].to_numpy())
    predicted = pipeline.predict(held.drop(columns=[TARGET]))
    metric = np.sqrt(mean_squared_log_error(held[TARGET].to_numpy(), predicted))
    return RunResult(float(metric), held.index.to_numpy(), predicted)
