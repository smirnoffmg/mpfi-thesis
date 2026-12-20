"""CES adapter: Kaggle kernel yizhu5/2-88-nyc-taxi-fare-prediction-yi-zhu (E70, 01.11.2026).

new-york-city-taxi-fare-prediction: the fare of a taxi ride. The notebook's LightGBM
model re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell
numbers are those of 2-88-nyc-taxi-fare-prediction-yi-zhu.ipynb.

  features — row by row, on training and holdout rows alike (cells 17–18, 20–22): the
             pickup time parsed from pickup_datetime without " UTC" and its hour, day,
             month, year and weekday; haversine distances (earth radius 6367 km) of
             pickup and dropoff to the city centre, seven counties and three airports,
             and pickup to dropoff; the author's surcharge flags county_dropoff_1/2,
             night_hour, peak_hour, to_from_jfk, jfk_rush_hour, ewr. key and
             pickup_datetime dropped. Column order is the author's.
  model    — the author's cleaning of the training rows, which needs the fare and so
             sits in the model step: rows with a gap dropped, then rows with a zero in
             any column (cell 15), then rows outside the author's bounds on the four
             coordinates, passenger_count in [0, 6] and the fare in [2, 200] (cell 16);
             the columns are still the raw ones there, the features above are row-wise,
             so cleaning after them selects the same rows. Then the drop of
             passenger_count, hour, day, month and weekday (cell 24), a 15 % split of
             the cleaned rows (train_test_split, random_state 111, cell 26) for early
             stopping after 500 rounds on RMSE, and lgbm.train with the author's params
             (cell 27: gbdt, regression, 31 leaves, lr 0.05, max_bin 5000,
             colsample_bytree 0.6, subsample 0.8 with bagging_fraction 1 and
             bagging_freq 20, min_split_gain 0.5, min_child_weight 1,
             min_child_samples 10, zero_as_missing, seed 0, num_rounds 50000). The test
             rows are predicted at the best iteration (cell 29).

The notebook as published fits nothing: the call of LGBMmodel (cell 28) and the
prediction (cell 29) are commented out; the function, the params and the comments
(best-iteration RMSE 3.25, final RMSE 2.88 in cell 30 and in the title) are those of the
model carried over, so the adapter runs the commented-out lines as written.

The params dict goes to LightGBM as the author wrote it; LightGBM resolves its aliases
itself, in the adapter as in the original run: num_rounds in params outranks the
num_boost_round argument (100000), and bagging_fraction 1, the main name, outranks its
alias subsample 0.8, so no rows are bagged; colsample_bytree (feature_fraction 0.6) is
the only seeded draw. The model seed is LightGBM's `seed` (the author's 0); the early
stopping split keeps the author's random_state 111. nthread is CES_N_JOBS instead of
the author's 4.

Today's libraries (20.10/7): pandas 3 refuses the author's format '%Y%m%d %H:%M:%S' on
'2009-06-15 17:26:21' (the author's pandas parsed it through its ISO path, the kernel
printed its shapes), so the format is '%Y-%m-%d %H:%M:%S'; early stopping and the log
are LightGBM callbacks.

The bounds of cell 16 were read by the author off Kaggle's test.csv (cell 7); they are
constants on features, not the target, and stay as written.

Not carried over: tables and plots (cells 4, 6–7, 9–13, 23), timing prints, reading
test.csv (cell 2, the holdout takes its place) and the submission (cell 29, which
refers to an undefined test_df_initial). The author reads the first 15 000 000 rows of
train.csv; here the competition frame of `check-data`.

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

NAME = "yizhu5/2-88-nyc-taxi-fare-prediction-yi-zhu"
COMPETITION = "new-york-city-taxi-fare-prediction"
TASK = "regression"
TARGET = "fare_amount"
METRIC = "rmse"
MSS_COLUMNS = ("pickup_datetime", "dropoff_longitude", "dropoff_latitude")  # 20.10/4
# The LightGBM settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("num_leaves", "min_child_samples")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
RAW = ['pickup_longitude', 'pickup_latitude', 'dropoff_longitude', 'dropoff_latitude', 'passenger_count']
LOW_CORR = ['passenger_count', 'hour', 'day', 'month', 'weekday']
NYC = (-74.0060, 40.7128)
POINTS = {
    'Nassau': (-73.5594, 40.6546), 'Suffolk': (-72.6151, 40.9849),
    'Westchester': (-73.7949, 41.1220), 'Rockland': (-73.9830, 41.1489),
    'Dutchess': (-73.7478, 41.7784), 'Orange': (-74.3118, 41.3912),
    'Putnam': (-73.7949, 41.4351), 'jfk': (-73.7781, 40.6413),
    'ewr': (-74.1745, 40.6895), 'lgr': (-73.8740, 40.7769),
}
PARAMS = {
    'boosting_type': 'gbdt', 'objective': 'regression', 'nthread': 4, 'num_leaves': 31,
    'learning_rate': 0.05, 'max_depth': -1, 'subsample': 0.8, 'bagging_fraction': 1,
    'max_bin': 5000, 'bagging_freq': 20, 'colsample_bytree': 0.6, 'metric': 'rmse',
    'min_split_gain': 0.5, 'min_child_weight': 1, 'min_child_samples': 10,
    'scale_pos_weight': 1, 'zero_as_missing': True, 'seed': 0, 'num_rounds': 50000,
}


def dist(pickup_longitude: Any, pickup_latitude: Any, dropoff_longitude: Any, dropoff_latitude: Any) -> Any:
    pickup_longitude, pickup_latitude, dropoff_longitude, dropoff_latitude = map(
        np.radians, [pickup_longitude, pickup_latitude, dropoff_longitude, dropoff_latitude])
    dlon = dropoff_longitude - pickup_longitude
    dlat = dropoff_latitude - pickup_latitude
    a = np.sin(dlat / 2.0) ** 2 + np.cos(pickup_latitude) * np.cos(dropoff_latitude) * np.sin(dlon / 2.0) ** 2
    return 6367 * (2 * np.arcsin(np.sqrt(a)))


def surcharges(df: pd.DataFrame) -> pd.DataFrame:
    """Cell 22."""
    near_center = df['pickup_distance_to_center'] <= 5
    df['county_dropoff_1'] = np.where(near_center & ((df['dropoff_distance_to_Nassau'] <= 21.3)
                                                     | (df['dropoff_distance_to_Westchester'] <= 22.4)), 1, 0)
    df['county_dropoff_2'] = np.where(near_center & ((df['dropoff_distance_to_Suffolk'] <= 48.7)
                                                     | (df['dropoff_distance_to_Rockland'] <= 14.1)
                                                     | (df['dropoff_distance_to_Dutchess'] <= 28.7)
                                                     | (df['dropoff_distance_to_Orange'] <= 29)
                                                     | (df['dropoff_distance_to_Putnam'] <= 15.7)), 1, 0)
    df['night_hour'] = np.where((df['hour'] >= 20) | (df['hour'] <= 6), 1, 0)
    df['peak_hour'] = np.where((df['hour'] >= 16) & (df['hour'] <= 20)
                               & (df['weekday'] >= 0) & (df['weekday'] <= 4), 1, 0)
    df['to_from_jfk'] = np.where(((df['pickup_distance_to_jfk'] <= 2) & (df['dropoff_distance_to_center'] <= 5))
                                 | (near_center & (df['dropoff_distance_to_jfk'] <= 2)), 1, 0)
    df['jfk_rush_hour'] = np.where((df['to_from_jfk'] == 1) & (df['hour'] >= 16) & (df['hour'] <= 20), 1, 0)
    df['ewr'] = np.where(near_center & (df['dropoff_distance_to_ewr'] <= 1), 1, 0)
    return df


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 17–18, 20–22: pickup time parts, distances to ten points, surcharge flags."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.drop(columns=['key'], errors='ignore').copy()
        date_time = pd.to_datetime(df['pickup_datetime'].astype(str).str[:-4], format='%Y-%m-%d %H:%M:%S')
        df['hour'] = date_time.dt.hour
        df['day'] = date_time.dt.day
        df['month'] = date_time.dt.month
        df['year'] = date_time.dt.year
        df['weekday'] = date_time.dt.weekday
        df = df.drop(columns=['pickup_datetime'])
        p_lon, p_lat = df['pickup_longitude'], df['pickup_latitude']
        d_lon, d_lat = df['dropoff_longitude'], df['dropoff_latitude']
        df['pickup_distance_to_center'] = dist(NYC[0], NYC[1], p_lon, p_lat)
        df['dropoff_distance_to_center'] = dist(NYC[0], NYC[1], d_lon, d_lat)
        for name, (lon, lat) in POINTS.items():
            df['pickup_distance_to_' + name] = dist(lon, lat, p_lon, p_lat)
            df['dropoff_distance_to_' + name] = dist(lon, lat, d_lon, d_lat)
        df['distance'] = dist(p_lon, p_lat, d_lon, d_lat)
        return surcharges(df)


def author_cleaning(train: pd.DataFrame) -> pd.DataFrame:
    """Cells 15–16 on the training rows, fare included; the raw columns decide."""
    train = train.dropna(how='any', axis='rows')
    train = train[~(train[['fare_amount'] + RAW] == 0).any(axis=1)]
    mask = train['pickup_longitude'].between(-74.3, -72.9)
    mask &= train['dropoff_longitude'].between(-74.3, -72.9)
    mask &= train['pickup_latitude'].between(40.5, 41.8)
    mask &= train['dropoff_latitude'].between(40.5, 41.7)
    mask &= train['passenger_count'].between(0, 6)
    mask &= train['fare_amount'].between(2, 200)
    return train[mask]


class EarlyStoppedLightGBM(RegressorMixin, BaseEstimator):
    """Cells 15–16, 24, 26–29: cleaning, column drop, lgbm.train stopping on 15 % of what is left."""

    def __init__(self, params: dict[str, Any] | None = None, stopping_rounds: int = 500,
                 valid_seed: int = 111, random_state: int = 0, num_leaves: int = 31,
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
        train = train.drop(columns=['fare_amount'] + LOW_CORR)
        x_train, x_test, y_train, y_test = train_test_split(
            train, target, test_size=0.15, random_state=self.valid_seed)
        params = {**(self.params or {}), 'nthread': N_JOBS, 'seed': self.random_state,
                  'num_leaves': self.num_leaves, 'min_child_samples': self.min_child_samples}
        self.booster_ = lgbm.train(
            params=params, train_set=lgbm.Dataset(x_train, y_train), num_boost_round=100000,
            valid_sets=lgbm.Dataset(x_test, y_test),
            callbacks=[lgbm.early_stopping(self.stopping_rounds, verbose=False)])
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X = X.drop(columns=[c for c in LOW_CORR if c in X.columns])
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
