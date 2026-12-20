"""CES adapter: Kaggle kernel stephaniestallworth/nyc-taxi-eda-regression-fivethirtyeight-viz (E70, 03.11.2026).

nyc-taxi-trip-duration: the duration of a taxi trip in seconds. The notebook's random
forest re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell numbers
are those of nyc-taxi-eda-regression-fivethirtyeight-viz.ipynb.

  rows     — the training rows the author keeps, chosen before the pipeline on the
             training part only (`author_rows`, cell 8): passenger_count above 0 and below
             9; pickup and dropoff longitude within [-74.03, -73.75] and latitude within
             [40.63, 40.85]; then trip_duration within mean ± 2 sd (np.std, ddof 0) of the
             rows left, inclusive. Of these the author fits on the first 80 % of
             train_test_split(test_size=0.2, random_state=0) (cell 47) — the forest that
             makes the submission (cells 53, 59) never sees the other 20 %; kept, with the
             author's fixed random_state 0. The holdout keeps every row, as the author's test.
  features — nothing fitted (`AuthorFeatures`, cells 12, 14, 42, 47, 57, 59): month, hour
             and day of week of pickup_datetime; store_and_fwd_flag N/Y → 0/1; the ten
             columns of cell 47 in the author's order (vendor_id, passenger_count, the four
             coordinates, store_and_fwd_flag, pickup_month, pickup_hour, pickup_weekday).
  model    — RandomForestRegressor(n_estimators=20), defaults otherwise (cell 53), on
             trip_duration in seconds. The author leaves it unseeded; here it takes the model
             seed (decision 01.11 (a)).

Not carried over: EDA, statistics and plots (cells 4–41: the duration histogram, trips by
day, boxplots, heatmaps, the KMeans clusters of cell 37, which only colour a plot, the
correlation matrix), the linear regression and decision tree the author tries and drops
(cells 49, 51), the scores on the author's internal 20 % (cells 49–53) and the submission
file (cell 60). dropoff_datetime is not in the competition frame (TRAIN_ONLY); the author
only splits it into date and time columns (cells 12, 14) and drops them unused (cell 44).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
RMSLE, the competition's own; predictions are durations in seconds.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_log_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "stephaniestallworth/nyc-taxi-eda-regression-fivethirtyeight-viz"
COMPETITION = "nyc-taxi-trip-duration"
TASK = "regression"
TARGET = "trip_duration"
METRIC = "rmsle"
MSS_COLUMNS = ("pickup_longitude", "dropoff_latitude", "pickup_latitude")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED
AUTHOR_SPLIT_SEED = 0

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

FEATURES = ['vendor_id', 'passenger_count', 'pickup_longitude',
            'pickup_latitude', 'dropoff_longitude', 'dropoff_latitude',
            'store_and_fwd_flag', 'pickup_month', 'pickup_hour',
            'pickup_weekday']


def author_rows(train: pd.DataFrame) -> pd.DataFrame:
    """Cell 8 on the training part."""
    df = train[train['passenger_count'] > 0]
    df = df[df['passenger_count'] < 9]
    df = df[df['pickup_longitude'] <= -73.75]
    df = df[df['pickup_longitude'] >= -74.03]
    df = df[df['pickup_latitude'] <= 40.85]
    df = df[df['pickup_latitude'] >= 40.63]
    df = df[df['dropoff_longitude'] <= -73.75]
    df = df[df['dropoff_longitude'] >= -74.03]
    df = df[df['dropoff_latitude'] <= 40.85]
    df = df[df['dropoff_latitude'] >= 40.63]
    mean = np.mean(df['trip_duration'])
    std = np.std(df['trip_duration'])
    df = df[df['trip_duration'] <= mean + 2 * std]
    return df[df['trip_duration'] >= mean - 2 * std]


class AuthorFeatures(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        pickup = pd.to_datetime(df['pickup_datetime'])
        df['pickup_month'] = pickup.dt.month
        df['pickup_hour'] = pickup.dt.hour
        df['pickup_weekday'] = pickup.dt.dayofweek
        df['store_and_fwd_flag'] = df['store_and_fwd_flag'].map({'N': 0, 'Y': 1})
        return df[FEATURES]


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("features", AuthorFeatures()),
        ("model", RandomForestRegressor(n_estimators=20, n_jobs=N_JOBS)),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    kept, held = author_rows(frame.loc[~test]), frame.loc[test]
    fit_rows, _ = train_test_split(kept, test_size=0.2, random_state=AUTHOR_SPLIT_SEED)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    pipeline.fit(fit_rows.drop(columns=[TARGET]), fit_rows[TARGET])
    predicted = pipeline.predict(held.drop(columns=[TARGET]))
    metric = np.sqrt(mean_squared_log_error(held[TARGET].to_numpy(), np.clip(predicted, 0, None)))
    return RunResult(float(metric), held.index.to_numpy(), predicted)
