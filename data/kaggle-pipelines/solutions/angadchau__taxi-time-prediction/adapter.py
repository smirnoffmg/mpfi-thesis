"""CES adapter: Kaggle kernel angadchau/taxi-time-prediction (E70).

nyc-taxi-trip-duration: the duration of a taxi trip in seconds, scored by RMSLE. The
notebook's LightGBM model re-expressed as a scikit-learn Pipeline; the notebook is not
executed. Cell numbers are those of taxi-time-prediction.ipynb.

  target   — log of trip_duration (cell 18); predictions go back by exp (cell 67).
  filter   — training rows with passenger_count 0 dropped (cell 22), after the log;
             done in `run` on the training part only, as the author does on train.
  features — the author's code applied to each part alike (cells 24, 27, 29, 32, 34,
             37, 38, 41, 42, 50–56): pickup_datetime parsed, weekday name mapped to
             1–7, hour, month, store_and_fwd_flag mapped N→0 / Y→1, and the haversine
             distance (radius 6371 km) row by row with the math module, as written; the
             seven columns of cells 62/64 in that order: vendor_id, passenger_count,
             store_and_fwd_flag, day_of_week, hour_of_the_day, month, distance. Each
             step works on a row alone, so nothing is fitted.
  model    — LGBMRegressor(n_estimators=500), every other setting at LightGBM's
             default (cell 65), on n_jobs threads.

Seeds: the author leaves LightGBM unseeded, so it runs on the library's default
subseeds (data_random_seed 1, feature_fraction_seed 2, bagging_seed 3, drop_seed 4,
objective_seed 5, extra_seed 6); run seed s sets each to its default + s, so seed 0
is the author's run (offset mapping). None of these subseeds is used at the author's
settings (no bagging, no feature subsampling, fewer rows than bin_construct_sample_cnt
200000), so every seed gives the same predictions.

Not carried over: listing the input folder (cell 0), displays, info() and plots
(cells 5, 8–17, 19–20, 23, 25–26, 28, 30–31, 33, 35–36, 39, 43, 49, 54) — nothing
from them reaches the submission — and the submission file (cells 66–67).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
RMSLE on the predicted durations; predictions are the durations.
"""

import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import mean_squared_log_error
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "angadchau/taxi-time-prediction"
COMPETITION = "nyc-taxi-trip-duration"
TASK = "regression"
TARGET = "trip_duration"
METRIC = "rmsle"
MSS_COLUMNS = ("pickup_longitude", "dropoff_latitude", "pickup_latitude")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
FEATURES = ['vendor_id', 'passenger_count', 'store_and_fwd_flag', 'day_of_week',
            'hour_of_the_day', 'month', 'distance']
DAYS = {'Monday': 1, 'Tuesday': 2, 'Wednesday': 3, 'Thursday': 4, 'Friday': 5,
        'Saturday': 6, 'Sunday': 7}
# LightGBM's own subseeds when no seed is given; run seed s adds s to each.
DEFAULT_SEEDS = {"data_random_seed": 1, "feature_fraction_seed": 2, "bagging_seed": 3,
                 "drop_seed": 4, "objective_seed": 5, "extra_seed": 6}


def haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    dLat = (lat2 - lat1) * math.pi / 180.0
    dLon = (lon2 - lon1) * math.pi / 180.0
    lat1 = (lat1) * math.pi / 180.0
    lat2 = (lat2) * math.pi / 180.0
    a = (pow(math.sin(dLat / 2), 2) +
         pow(math.sin(dLon / 2), 2) *
         math.cos(lat1) * math.cos(lat2))
    rad = 6371
    c = 2 * math.asin(math.sqrt(a))
    return rad * c


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 24–61 (and 27, 50–61 on test): row-wise features, the seven columns of cell 62."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        df["pickup_datetime"] = pd.to_datetime(df["pickup_datetime"])
        df['day_of_week'] = df['pickup_datetime'].dt.day_name()
        df['hour_of_the_day'] = df['pickup_datetime'].dt.hour
        df['month'] = df['pickup_datetime'].dt.month
        df['store_and_fwd_flag'] = df['store_and_fwd_flag'].map({'N': 0, 'Y': 1})
        df['day_of_week'] = df['day_of_week'].map(DAYS)
        df['distance'] = df.apply(lambda row: haversine(row['pickup_latitude'], row['pickup_longitude'],
                                                        row['dropoff_latitude'], row['dropoff_longitude']), axis=1)
        df['distance'] = df['distance'].astype(float)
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
        ("model", LGBMRegressor(n_estimators=500, n_jobs=N_JOBS, verbose=-1, **DEFAULT_SEEDS)),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    pipeline = pipeline.set_params(**{f"model__{k}": v + model_seed for k, v in DEFAULT_SEEDS.items()})
    train, held = frame.loc[~test], frame.loc[test]
    features = [c for c in frame.columns if c not in ("id", TARGET)]
    log_target = np.log(train[TARGET])
    kept = (train['passenger_count'] != 0).to_numpy()
    pipeline.fit(train.loc[kept, features], log_target[kept].to_numpy())
    predicted = np.exp(pipeline.predict(held[features]))
    metric = float(np.sqrt(mean_squared_log_error(held[TARGET], predicted)))
    return RunResult(metric, held.index.to_numpy(), predicted)
