"""CES adapter: Kaggle kernel quentinmonmousseau/ml-workflow-lightgbm-0-37-randomforest-0-39 (E70).

nyc-taxi-trip-duration: the duration of a taxi trip in seconds. The notebook's model
re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell numbers are
those of ml-workflow-lightgbm-0-37-randomforest-0-39.ipynb.

  features — the author's feature code, applied to each frame on its own as the author
             does to train and test (cells 32–37): one-hot columns of store_and_fwd_flag
             (N, Y) and vendor_id (1, 2) by pd.get_dummies of the frame itself, month,
             ISO week, weekday, hour and minute of the day of pickup_datetime, haversine
             distance and bearing ("direction") between pickup and dropoff; id,
             pickup_datetime and the raw categorical columns are not features (cells 34,
             47, 68). Columns in the author's order.
  model    — training rows filtered as the author does (cells 21, 22, 25, 39, 42):
             trip_duration < 5900 s, passenger_count > 0, pickup_longitude > -100,
             pickup_latitude < 50, distance < 200 km and distance / log(trip_duration) < 30
             (the "speed" of cell 40 is taken after the log of cell 30, as written); target
             log(trip_duration) (cell 30); lgb.train with the params of cell 63
             (learning_rate 0.1, max_depth 25, num_leaves 1000, regression,
             feature_fraction 0.9, bagging_fraction 0.5, max_bin 1000) for 1500 rounds on
             all remaining rows (cell 67); prediction exp(booster.predict) (cells 68–69).

bagging_fraction without bagging_freq draws no bags, in the author's LightGBM as in ours,
so the only random step is feature_fraction. The author sets no seed: LightGBM then uses
its default feature_fraction_seed 2. The model seed goes to both `seed` and
`feature_fraction_seed`, so the author's run is model seed 2. The thresholds of the row
filters and the LightGBM settings are typed in by the author (see check.json, e70.review).
dropoff_datetime is not in the shared frame (12.10/12); cell 34 only drops it.

Not transferred: EDA, prints and plots (cells 6, 7, 10, 13, 14, 17, 19, 23, 24, 28, 38, 41,
the plot lines of cell 30) and the correlation heatmap (cell 44); the
train_test_split of cell 48 and the RMSE import of cell 51, used only by commented-out
trials; the commented-out GradientBoosting, RandomForest, LGBMRegressor, cross-validation and
RandomizedSearchCV cells (53–55, 58, 61, 65, 66); the submission file (cell 70).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric RMSLE
on trip_duration in seconds, as the competition scores it.
"""

import os
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.metrics import mean_squared_log_error
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "quentinmonmousseau/ml-workflow-lightgbm-0-37-randomforest-0-39"
COMPETITION = "nyc-taxi-trip-duration"
TASK = "regression"
TARGET = "trip_duration"
METRIC = "rmsle"
MSS_COLUMNS = ("pickup_longitude", "dropoff_latitude", "pickup_latitude")  # 20.10/4
MODEL_PARAMS = ("num_leaves", "max_depth")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

LGB_PARAMS = {
    'learning_rate': 0.1,
    'max_depth': 25,
    'num_leaves': 1000,
    'objective': 'regression',
    'feature_fraction': 0.9,
    'bagging_fraction': 0.5,
    'max_bin': 1000}


def ft_haversine_distance(lat1: Any, lng1: Any, lat2: Any, lng2: Any) -> Any:
    lat1, lng1, lat2, lng2 = map(np.radians, (lat1, lng1, lat2, lng2))
    AVG_EARTH_RADIUS = 6371
    lat = lat2 - lat1
    lng = lng2 - lng1
    d = np.sin(lat * 0.5) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(lng * 0.5) ** 2
    h = 2 * AVG_EARTH_RADIUS * np.arcsin(np.sqrt(d))
    return h


def ft_degree(lat1: Any, lng1: Any, lat2: Any, lng2: Any) -> Any:
    lng_delta_rad = np.radians(lng2 - lng1)
    lat1, lng1, lat2, lng2 = map(np.radians, (lat1, lng1, lat2, lng2))
    y = np.sin(lng_delta_rad) * np.cos(lat2)
    x = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(lng_delta_rad)
    return np.degrees(np.arctan2(y, x))


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 32–37 on one frame; get_dummies sees only that frame, as for the author's test."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        df = pd.concat([df, pd.get_dummies(df['store_and_fwd_flag'])], axis=1)
        df.drop(['store_and_fwd_flag'], axis=1, inplace=True)
        df = pd.concat([df, pd.get_dummies(df['vendor_id'])], axis=1)
        df.drop(['vendor_id'], axis=1, inplace=True)
        df['pickup_datetime'] = pd.to_datetime(df.pickup_datetime)
        df['month'] = df.pickup_datetime.dt.month
        # dt.week was the ISO week as int64; pandas 2 removed it (20.10/7).
        df['week'] = df.pickup_datetime.dt.isocalendar().week.astype('int64')
        df['weekday'] = df.pickup_datetime.dt.weekday
        df['hour'] = df.pickup_datetime.dt.hour
        df['minute'] = df.pickup_datetime.dt.minute
        df['minute_oftheday'] = df['hour'] * 60 + df['minute']
        df.drop(['minute'], axis=1, inplace=True)
        df.drop(['pickup_datetime'], axis=1, inplace=True)
        df['distance'] = ft_haversine_distance(df['pickup_latitude'].values,
                                               df['pickup_longitude'].values,
                                               df['dropoff_latitude'].values,
                                               df['dropoff_longitude'].values)
        df['direction'] = ft_degree(df['pickup_latitude'].values,
                                    df['pickup_longitude'].values,
                                    df['dropoff_latitude'].values,
                                    df['dropoff_longitude'].values)
        return df.drop(['id'], axis=1)


class AuthorLightGBM(RegressorMixin, BaseEstimator):
    """Cells 21–25, 30, 39–42, 63, 67–69: row filters, log target, lgb.train, exp."""

    def __init__(self, num_boost_round: int = 1500, num_leaves: int = 1000,
                 max_depth: int = 25, random_state: int = 2) -> None:
        self.num_boost_round = num_boost_round
        self.num_leaves = num_leaves
        self.max_depth = max_depth
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "AuthorLightGBM":
        y = pd.Series(np.asarray(y, dtype=float), index=X.index)
        keep = (y < 5900) & (X.passenger_count > 0)
        keep &= (X.pickup_longitude > -100) & (X.pickup_latitude < 50)
        log_y = np.log(y.where(keep, 1.0))
        keep &= X.distance < 200
        keep &= (X.distance / log_y) < 30
        self.kept_ = int(keep.sum())
        params = {**LGB_PARAMS, "num_leaves": self.num_leaves, "max_depth": self.max_depth,
                  "seed": self.random_state, "feature_fraction_seed": self.random_state,
                  "num_threads": N_JOBS, "verbose": -1}
        self.columns_ = X.columns
        self.booster_ = lgb.train(params, lgb.Dataset(X[keep], log_y[keep]),
                                  num_boost_round=self.num_boost_round)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.exp(self.booster_.predict(X[self.columns_]))


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", AuthorLightGBM())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    predictions = pipeline.predict(features.loc[test])
    metric = np.sqrt(mean_squared_log_error(frame.loc[test, TARGET], predictions))
    return RunResult(float(metric), frame.index[test].to_numpy(), predictions)
