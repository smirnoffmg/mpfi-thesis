"""CES adapter: Kaggle kernel javohirtoshqorgonov/taxi-fare-prediction (E70, 01.11.2026).

new-york-city-taxi-fare-prediction: the fare of a taxi ride. The notebook's LightGBM
model re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell
numbers are those of taxi-fare-prediction.ipynb.

  features — row by row, on training and holdout rows alike (cells 24–26, 30, 32–33):
             hour, day, month, weekday and year of pickup_datetime; the sums of the
             haversine distances pickup→point and point→dropoff for JFK, EWR, LGA, the
             Statue of Liberty and lower Manhattan (jfk_dist … nyc_dist); the pickup to
             dropoff haversine distance and the author's bearing; the four coordinates
             turned to radians; key and pickup_datetime dropped. Column order is the
             author's.
  model    — the author's cleaning of the training rows, which needs the fare and so
             sits in the model step: rows with a gap dropped (cell 21), then fares
             outside (0, 500] and rows with any zero coordinate (cell 22; a zero stays
             zero in radians, so the test is the same after the features). Then cell 36:
             a 10 % split of what is left (train_test_split, random_state 123) for early
             stopping after 500 rounds on RMSE, and lgbm.train with the author's params
             (gbdt, regression, 31 leaves, lr 0.05, max_bin 5000, colsample_bytree 0.6,
             subsample 0.8 with bagging_fraction 1 and bagging_freq 20, min_split_gain
             0.5, min_child_weight 1, min_child_samples 10, zero_as_missing, seed 0,
             num_rounds 50000) and year, month, day and weekday as categorical
             features. The test rows are predicted at the best iteration (cell 38).

The params dict goes to LightGBM as the author wrote it; LightGBM resolves its aliases
itself, in the adapter as in the original run: num_rounds in params outranks the
num_boost_round argument (10000), and bagging_fraction 1, the main name, outranks its
alias subsample 0.8, so no rows are bagged; colsample_bytree (feature_fraction 0.6) is
the only seeded draw. The model seed is LightGBM's `seed` (the author's 0); the early
stopping split keeps the author's random_state 123. nthread is CES_N_JOBS instead of
the author's 4.

Today's LightGBM (20.10/7): Dataset takes no `silent`, early stopping and the log are
callbacks.

Not carried over: imports of seaborn and matplotlib, tables and plots (cells 9–17, 19),
reading test.csv and sample_submission.csv (cell 7, the holdout takes their place) and
the submission file (cell 38). The author reads the first 500 000 rows of train.csv;
here the competition frame of `check-data`.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
RMSE (the competition's), predictions are fares.
"""

import os
from pathlib import Path
from typing import Any

import lightgbm as lgbm
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "javohirtoshqorgonov/taxi-fare-prediction"
COMPETITION = "new-york-city-taxi-fare-prediction"
TASK = "regression"
TARGET = "fare_amount"
METRIC = "rmse"
MSS_COLUMNS = ("pickup_datetime", "dropoff_longitude", "dropoff_latitude")  # 20.10/4
# The LightGBM settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("num_leaves", "min_child_samples")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
CATEGORICAL = ['year', 'month', 'day', 'weekday']
AIRPORTS = {
    'jfk': (40.639722, -73.778889),
    'ewr': (40.6925, -74.168611),
    'lga': (40.77725, -73.872611),
    'sol': (40.6892, -74.0445),
    'nyc': (40.7141667, -74.0063889),
}
PARAMS = {
    'boosting_type': 'gbdt', 'objective': 'regression', 'nthread': 4, 'num_leaves': 31,
    'learning_rate': 0.05, 'max_depth': -1, 'subsample': 0.8, 'bagging_fraction': 1,
    'max_bin': 5000, 'bagging_freq': 20, 'colsample_bytree': 0.6, 'metric': 'rmse',
    'min_split_gain': 0.5, 'min_child_weight': 1, 'min_child_samples': 10,
    'scale_pos_weight': 1, 'zero_as_missing': True, 'seed': 0, 'num_rounds': 50000,
}


def sphere_dist(pickup_lat: Any, pickup_lon: Any, dropoff_lat: Any, dropoff_lon: Any) -> Any:
    R_earth = 6371
    pickup_lat, pickup_lon, dropoff_lat, dropoff_lon = map(
        np.radians, [pickup_lat, pickup_lon, dropoff_lat, dropoff_lon])
    dlat = dropoff_lat - pickup_lat
    dlon = dropoff_lon - pickup_lon
    a = np.sin(dlat / 2.0) ** 2 + np.cos(pickup_lat) * np.cos(dropoff_lat) * np.sin(dlon / 2.0) ** 2
    return 2 * R_earth * np.arcsin(np.sqrt(a))


def sphere_dist_bear(pickup_lat: Any, pickup_lon: Any, dropoff_lat: Any, dropoff_lon: Any) -> Any:
    pickup_lat, pickup_lon, dropoff_lat, dropoff_lon = map(
        np.radians, [pickup_lat, pickup_lon, dropoff_lat, dropoff_lon])
    dlon = pickup_lon - dropoff_lon
    return np.arctan2(np.sin(dlon * np.cos(dropoff_lat)),
                      np.cos(pickup_lat) * np.sin(dropoff_lat)
                      - np.sin(pickup_lat) * np.cos(dropoff_lat) * np.cos(dlon))


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 30, 26, 32–33: pickup time parts, distances, bearing, radians."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        pickup = pd.to_datetime(df['pickup_datetime'], format="%Y-%m-%d %H:%M:%S UTC")
        df['pickup_datetime'] = pickup
        df['hour'] = pickup.dt.hour
        df['day'] = pickup.dt.day
        df['month'] = pickup.dt.month
        df['weekday'] = pickup.dt.weekday
        df['year'] = pickup.dt.year
        p_lat, p_lon = df['pickup_latitude'], df['pickup_longitude']
        d_lat, d_lon = df['dropoff_latitude'], df['dropoff_longitude']
        for name, (lat, lon) in AIRPORTS.items():
            df[name + '_dist'] = sphere_dist(p_lat, p_lon, lat, lon) + sphere_dist(lat, lon, d_lat, d_lon)
        df['distance'] = sphere_dist(p_lat, p_lon, d_lat, d_lon)
        df['bearing'] = sphere_dist_bear(p_lat, p_lon, d_lat, d_lon)
        for column in ['pickup_latitude', 'pickup_longitude', 'dropoff_latitude', 'dropoff_longitude']:
            df[column] = np.radians(df[column])
        return df.drop(columns=['key', 'pickup_datetime'])


def author_cleaning(train: pd.DataFrame) -> pd.DataFrame:
    """Cells 21–22 on the training rows, fare included."""
    train = train.dropna(how='any', axis='rows')
    return train[(train.fare_amount > 0) & (train.fare_amount <= 500)
                 & ((train.pickup_longitude != 0) & (train.pickup_latitude != 0)
                    & (train.dropoff_longitude != 0) & (train.dropoff_latitude != 0))]


class EarlyStoppedLightGBM(RegressorMixin, BaseEstimator):
    """Cells 21–22 and 36: cleaning, then lgbm.train stopping on 10 % of what is left."""

    def __init__(self, params: dict[str, Any] | None = None, stopping_rounds: int = 500,
                 valid_seed: int = 123, random_state: int = 0, num_leaves: int = 31,
                 min_child_samples: int = 10) -> None:
        self.params = params
        self.stopping_rounds = stopping_rounds
        self.valid_seed = valid_seed
        self.random_state = random_state
        self.num_leaves = num_leaves
        self.min_child_samples = min_child_samples

    def fit(self, X: pd.DataFrame, y: Any) -> "EarlyStoppedLightGBM":
        train = author_cleaning(X.assign(fare_amount=np.asarray(y, dtype=float)))
        target = train['fare_amount']
        train = train.drop(columns=['fare_amount'])
        x_train, x_test, y_train, y_test = train_test_split(
            train, target, random_state=self.valid_seed, test_size=0.10)
        params = {**(self.params or {}), 'nthread': N_JOBS, 'seed': self.random_state,
                  'num_leaves': self.num_leaves, 'min_child_samples': self.min_child_samples}
        train_set = lgbm.Dataset(x_train, y_train, categorical_feature=CATEGORICAL)
        valid_set = lgbm.Dataset(x_test, y_test, categorical_feature=CATEGORICAL)
        self.booster_ = lgbm.train(
            params, train_set=train_set, num_boost_round=10000, valid_sets=valid_set,
            callbacks=[lgbm.early_stopping(self.stopping_rounds, verbose=False)])
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.booster_.predict(X, num_iteration=self.booster_.best_iteration)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", EarlyStoppedLightGBM(dict(PARAMS)))])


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
