"""CES adapter: Kaggle kernel pnprabakaran/ny-city-taxi-fare-exploration-with-dask-and-dxgb (E70, 01.11.2026).

new-york-city-taxi-fare-prediction: the fare of a taxi ride. The notebook's dask_xgboost
model re-expressed as a scikit-learn Pipeline on pandas; the notebook is not executed.
Cell numbers are those of ny-city-taxi-fare-exploration-with-dask-and-dxgb.ipynb.

  features — row by row, on training and holdout rows alike: the four coordinates as
             float32 (cell 7, the author's dtypes); year, month, day, weekday, hour and
             minute of pickup_datetime (cell 9); the author's haversine distances in miles
             pickup→dropoff, pickup and dropoff to JFK, EWR and LGA, city centre→pickup
             (with the author's swapped latitude/longitude of the centre, kept), and the
             longitude and latitude differences (cells 16–17). key, pickup_datetime and
             passenger_count dropped (cells 7, 47, 59). Column order is the author's.
  model    — the author's cleaning of the training rows, which needs the fare and so
             sits in the model step: rows with a gap dropped, rows with a zero fare or
             coordinate, fares outside (0, 100), rides with the same pickup and dropoff,
             coordinates outside the bounding box (-74.5, -72.8, 40.5, 41.8) (cell 9),
             rides of 0.05 mile or less (cell 17). Then the 70/30 dask random_split of
             cell 47 (random_state 0), restated in numpy for the one partition the
             author's frame has, and on the 70 % dxgb.train (cells 49–50) with the
             author's params: max_depth 7, subsample 0.8, gamma 1, colsample_bytree 0.9,
             seed 0, eval_metric rmse. num_boost_round, nfold, boosting_type and silent
             sit in params, which xgboost does not read, and dask_xgboost passes no
             num_boost_round to xgb.train: the model has xgb.train's default 10 rounds,
             in the original run as here. The holdout is predicted by the booster (cell 62).

The model seed is xgboost's seed and the random_split's random_state together (the
author's 0 for both); nthread is CES_N_JOBS. dask and its distributed scheduler only
carry pandas frames between steps; with one partition the rows and their order are those
of pandas, and xgboost.dask on one worker trains the booster xgb.train does.

Not carried over: the 4 % dd.sample of cell 9 (unseeded, it sets how much of the 55 M-row
train.csv to read, as frac = 0.0005 of cell 7 was meant to; the competition frame of
`check-data` takes its place, so the model sees the whole training part); the row count
(cell 5), tables and dtypes (cells 11–14, 19, 44–45, 60–61, 65–66), folium maps (cells
21–23), fare statistics and plots (cells 26–42), RMSE on the author's own 30 % (cell 54),
feature importance (cell 56) and the submission file (cell 64).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
RMSE (the competition's), predictions are fares.
"""

import os
from math import asin, cos, sqrt
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "pnprabakaran/ny-city-taxi-fare-exploration-with-dask-and-dxgb"
COMPETITION = "new-york-city-taxi-fare-prediction"
TASK = "regression"
TARGET = "fare_amount"
METRIC = "rmse"
MSS_COLUMNS = ("pickup_datetime", "dropoff_longitude", "dropoff_latitude")  # 20.10/4
# The xgboost settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "gamma")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
COORDS = ["pickup_longitude", "pickup_latitude", "dropoff_longitude", "dropoff_latitude"]
DISTANCES = ['distance_between_pickup_dropoff', 'distance_between_pickup_jfk',
             'distance_between_dropoff_jfk', 'distance_between_pickup_ewr',
             'distance_between_dropoff_ewr', 'distance_between_pickup_lga',
             'distance_between_dropoff_lga', 'distance_between_citycenter_pickup',
             'longitude_diff', 'latitude_diff']
BB = (-74.5, -72.8, 40.5, 41.8)
PARAMS = {'eval_metric': 'rmse', 'num_boost_round': 100, 'max_depth': 7, 'seed': 0,
          'subsample': 0.8, 'silent': True, 'gamma': 1, 'colsample_bytree': 0.9,
          'nfold': 3, 'boosting_type': 'gbdt'}
# dask_xgboost.train hands xgb.train no num_boost_round; params' own one is not read.
ROUNDS = 10


def distance_haversine(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    p = 0.017453292519943295
    a = 0.5 - cos((lat2 - lat1) * p) / 2 + cos(lat1 * p) * cos(lat2 * p) * (1 - cos((lon2 - lon1) * p)) / 2
    return 12742 * asin(sqrt(a)) * 0.62137


def distance_rows(p_lon: float, p_lat: float, d_lon: float, d_lat: float) -> list[float]:
    nyc_coord = (40.7141667, -74.0063889,)
    jfk_coord = (40.639722, -73.778889)
    ewr_coord = (40.6925, -74.168611)
    lga_coord = (40.77725, -73.872611)
    return [distance_haversine(p_lon, p_lat, d_lon, d_lat),
            distance_haversine(p_lon, p_lat, jfk_coord[1], jfk_coord[0]),
            distance_haversine(jfk_coord[1], jfk_coord[0], d_lon, d_lat),
            distance_haversine(p_lon, p_lat, ewr_coord[1], ewr_coord[0]),
            distance_haversine(ewr_coord[1], ewr_coord[0], d_lon, d_lat),
            distance_haversine(p_lon, p_lat, lga_coord[1], lga_coord[0]),
            distance_haversine(lga_coord[1], lga_coord[0], d_lon, d_lat),
            distance_haversine(nyc_coord[0], nyc_coord[1], p_lon, p_lat),
            p_lon - d_lon,
            p_lat - d_lat]


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 7, 9, 16–17: float32 coordinates, pickup time parts, distances."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        coords = X[COORDS].astype('float32').reset_index(drop=True)
        pickup = pd.to_datetime(X['pickup_datetime']).reset_index(drop=True)
        parts = pd.DataFrame({
            'pickup_year': pickup.dt.year, 'pickup_month': pickup.dt.month,
            'pickup_dd': pickup.dt.day, 'pickup_weekday': pickup.dt.weekday,
            'pickup_hour': pickup.dt.hour, 'pickup_minute': pickup.dt.minute,
        })
        # pandas' row apply hands distance_rows Python floats of the float32 values.
        rows = [distance_rows(*row) for row in coords.to_numpy().tolist()]
        distances = pd.DataFrame(rows, columns=DISTANCES, dtype='float64')
        out = pd.concat([coords, parts, distances], axis=1)
        out.index = X.index
        return out


def author_cleaning(df: pd.DataFrame) -> pd.DataFrame:
    """Cell 9 and the distance cut of cell 17 on the training rows, fare included."""
    df = df.dropna(how="any", subset=['fare_amount', 'pickup_year', *COORDS])
    df = df[(df[['fare_amount', *COORDS]] != 0).all(axis=1)]
    df = df.loc[(df.fare_amount > 0) & (df.fare_amount < 100)
                & ~(((df.pickup_longitude - df.dropoff_longitude) == 0)
                    & ((df.pickup_latitude - df.dropoff_latitude) == 0))]
    df = df[(df.pickup_longitude >= BB[0]) & (df.pickup_longitude <= BB[1])
            & (df.pickup_latitude >= BB[2]) & (df.pickup_latitude <= BB[3])
            & (df.dropoff_longitude >= BB[0]) & (df.dropoff_longitude <= BB[1])
            & (df.dropoff_latitude >= BB[2]) & (df.dropoff_latitude <= BB[3])]
    return df.loc[df.distance_between_pickup_dropoff > 0.05]


def dask_split_first(n: int, frac: list[float], random_state: int) -> np.ndarray:
    """Rows of the first piece of dask's random_split on one partition."""
    state = np.random.RandomState(random_state)
    partition_state = np.frombuffer(state.bytes(624 * 4), dtype="<u4")
    x = np.random.RandomState(partition_state).random_sample(n)
    bounds = np.cumsum([0] + list(frac))
    return (x >= bounds[0]) & (x < bounds[1])


class DaskXGBoost(RegressorMixin, BaseEstimator):
    """Cells 9, 17, 47–50: cleaning, the 70 % random_split, dxgb.train."""

    def __init__(self, params: dict[str, Any] | None = None, random_state: int = 0,
                 max_depth: int = 7, gamma: float = 1) -> None:
        self.params = params
        self.random_state = random_state
        self.max_depth = max_depth
        self.gamma = gamma

    def fit(self, X: pd.DataFrame, y: Any) -> "DaskXGBoost":
        df = author_cleaning(X.assign(fare_amount=np.asarray(y, dtype='float32')))
        keep = dask_split_first(len(df), [0.7, 0.3], self.random_state)
        train = df[keep]
        params = {**(self.params or {}), 'seed': self.random_state, 'nthread': N_JOBS,
                  'max_depth': self.max_depth, 'gamma': self.gamma}
        dtrain = xgb.DMatrix(train.drop(columns=['fare_amount']), train['fare_amount'], nthread=N_JOBS)
        self.booster_ = xgb.train(params, dtrain, num_boost_round=ROUNDS)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.booster_.predict(xgb.DMatrix(X, nthread=N_JOBS))


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", DaskXGBoost(dict(PARAMS)))])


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
