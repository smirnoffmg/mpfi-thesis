"""CES adapter: Kaggle kernel belkacemmamou/nyc-taxi-duration-prediction (E70, 04.11.2026).

nyc-taxi-trip-duration: the duration of a taxi trip in seconds. The notebook's model
re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell numbers are
those of nyc-taxi-duration-prediction.ipynb.

  features — row-wise, kept as written: pickup_datetime parsed, month, ISO week,
             weekday, hour and minute of the day from it (cell 6); store_and_fwd_flag
             one-hot as columns N and Y (cell 7; the author encodes train and test
             apart with get_dummies, which for a row is its own flag, so here the flag
             compared with "N" and "Y"); haversine distance in km (cell 9) and bearing in
             degrees (cell 11); the 14 columns of cell 19 in the author's order.
  model    — training rows only (cell 17): trips of 200 km or more dropped, then rows
             with distance / trip_duration of 30 or more (km per second) dropped; target
             log1p(trip_duration) (cell 19); 80/20 split of those rows with
             random_state 1, then 60 % of the 20 % kept for early stopping, again with
             random_state 1 (cell 21; both seeds fixed by the author and kept);
             xgb.train with max_depth 10, eta 0.05, subsample 0.8, colsample_bylevel 1,
             min_child_weight 10, up to 2000 rounds, stopping after 50 rounds without
             gain on that 12 % (cell 21); prediction exp(z) - 1 (cell 22).

The speed filter uses the training part's target (02.11 (c)); both thresholds and the
booster settings are typed in by the author (04.11 (j)). On the shared training part
neither filter drops a row (80000 of 80000 kept).

Not carried over: listing of /kaggle/input (cell 2), plots (13, 15, the boxplots of 17,
29–31, 33), validation residuals (25, 27), the submission file (35). vendor_id dummies
(cell 7) are made but not among the features of cell 19, so they are not built here.

Seeds: the author sets no booster seed (xgboost's default seed 0); here the run's model
seed replaces it — the library default seed replaced by the run seed. Threads: the
author's nthread 3 is replaced by CES_N_JOBS. Today's libraries (20.10/7): pandas 3 and
xgboost 3.4.1; the frame's pickup_datetime is parsed by pd.to_datetime as in the author's
code.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
RMSLE (the competition's), predictions are trip durations in seconds.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.metrics import mean_squared_log_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "belkacemmamou/nyc-taxi-duration-prediction"
COMPETITION = "nyc-taxi-trip-duration"
TASK = "regression"
TARGET = "trip_duration"
METRIC = "rmsle"
MSS_COLUMNS = ("pickup_longitude", "dropoff_latitude", "pickup_latitude")  # 20.10/4
# The booster's settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "min_child_weight")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

FEATURE_COLS = ['passenger_count', 'pickup_longitude', 'pickup_latitude',
                'dropoff_longitude', 'dropoff_latitude', 'N', 'Y', 'month',
                'week', 'weekday', 'hour', 'minute_oftheday', 'distance', 'direction']


def ft_haversine_distance(lat1: Any, lng1: Any, lat2: Any, lng2: Any) -> Any:
    AVG_EARTH_RADIUS = 6371
    lat1, lng1, lat2, lng2 = map(np.radians, (lat1, lng1, lat2, lng2))
    dlat = lat2 - lat1
    dlng = lng2 - lng1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlng / 2) ** 2
    c = 2 * np.arcsin(np.sqrt(a))
    return AVG_EARTH_RADIUS * c


def ft_degree(lat1: Any, lng1: Any, lat2: Any, lng2: Any) -> Any:
    lng_delta_rad = np.radians(lng2 - lng1)
    lat1, lng1, lat2, lng2 = map(np.radians, (lat1, lng1, lat2, lng2))
    y = np.sin(lng_delta_rad) * np.cos(lat2)
    x = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(lng_delta_rad)
    return np.degrees(np.arctan2(y, x))


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 6, 7, 9, 11 and the column list of cell 19; distance is kept for the filter."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        df['pickup_datetime'] = pd.to_datetime(df['pickup_datetime'])
        df['month'] = df['pickup_datetime'].dt.month
        df['week'] = df['pickup_datetime'].dt.isocalendar().week
        df['weekday'] = df['pickup_datetime'].dt.weekday
        df['hour'] = df['pickup_datetime'].dt.hour
        minute = df['pickup_datetime'].dt.minute
        df['minute_oftheday'] = df['hour'] * 60 + minute
        df['N'] = df['store_and_fwd_flag'] == 'N'
        df['Y'] = df['store_and_fwd_flag'] == 'Y'
        df['distance'] = ft_haversine_distance(df['pickup_latitude'], df['pickup_longitude'],
                                               df['dropoff_latitude'], df['dropoff_longitude'])
        df['direction'] = ft_degree(df['pickup_latitude'].values, df['pickup_longitude'].values,
                                    df['dropoff_latitude'].values, df['dropoff_longitude'].values)
        return df[FEATURE_COLS]


class EarlyStoppedXGB(RegressorMixin, BaseEstimator):
    """Cells 17, 19, 21, 22: outlier filter, log target, two fixed splits, xgb.train."""

    def __init__(self, max_depth: int = 10, min_child_weight: int = 10, eta: float = 0.05,
                 subsample: float = 0.8, num_boost_round: int = 2000,
                 early_stopping_rounds: int = 50, split_seed: int = 1,
                 random_state: int = 0) -> None:
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight
        self.eta = eta
        self.subsample = subsample
        self.num_boost_round = num_boost_round
        self.early_stopping_rounds = early_stopping_rounds
        self.split_seed = split_seed
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "EarlyStoppedXGB":
        duration = pd.Series(np.asarray(y), index=X.index)
        keep = X['distance'] < 200
        X, duration = X[keep], duration[keep]
        keep = (X['distance'] / duration) < 30
        X, duration = X[keep], duration[keep]
        target = np.log1p(duration)
        x_train, x_valid, y_train, y_valid = train_test_split(
            X, target, test_size=0.2, random_state=self.split_seed)
        Xcv, Xv, Zcv, Zv = train_test_split(x_valid, y_valid, test_size=0.4,
                                            random_state=self.split_seed)
        data_tr = xgb.DMatrix(x_train, label=y_train)
        data_cv = xgb.DMatrix(Xcv, label=Zcv)
        params = {'max_depth': self.max_depth, 'objective': 'reg:squarederror', 'eta': self.eta,
                  'subsample': self.subsample, 'colsample_bylevel': 1,
                  'min_child_weight': self.min_child_weight, 'nthread': N_JOBS,
                  'seed': self.random_state}
        self.booster_ = xgb.train(params, data_tr, num_boost_round=self.num_boost_round,
                                  evals=[(data_tr, 'train'), (data_cv, 'valid')],
                                  early_stopping_rounds=self.early_stopping_rounds,
                                  verbose_eval=False)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        z_test = self.booster_.predict(xgb.DMatrix(X))
        return np.exp(z_test) - 1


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
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    predicted = pipeline.predict(features.loc[test])
    metric = float(np.sqrt(mean_squared_log_error(frame.loc[test, TARGET], np.clip(predicted, 0, None))))
    return RunResult(metric, frame.index[test].to_numpy(), predicted)
