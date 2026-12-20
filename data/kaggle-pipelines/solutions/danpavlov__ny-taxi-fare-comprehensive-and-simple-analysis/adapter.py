"""CES adapter: Kaggle kernel danpavlov/ny-taxi-fare-comprehensive-and-simple-analysis (E70).

new-york-city-taxi-fare-prediction: the fare of a taxi ride in New York. The notebook's
XGBoost model re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell
numbers are those of ny-taxi-fare-comprehensive-and-simple-analysis.ipynb.

  read     — the training part in the author's types (cells 9–10): fare and coordinates
             float32, passenger_count uint8; the holdout keeps the types pandas reads
             (cell 6), as the author's test does. In `run`, on the training part only.
  clean    — rows with a gap dropped (cell 20); fare > 0, both longitudes < -72, both
             latitudes in (40, 44), 0 < passengers < 10 (cell 21). Training part only, as
             the author does; the holdout is predicted whole. In `run`.
  features — distance by the author's haversine row loop, R 6373 km (cells 27–28; cell 26
             defines a geopy variant that is never called); hour, weekday, month and year
             of the pickup after " UTC" is cut off (cells 30–31); the nearer of pickup and
             dropoff distances to JFK, EWR and LGA airports (cells 33–35); key and
             pickup_datetime dropped (cells 43, 47).
  model    — xgb.train, objective squared error (the author's reg:linear), metric RMSE,
             up to 400 rounds, stopping after 30 on a 20 % split of the rows it is given
             (cells 46, 59–60); prediction with the trees up to the best iteration (cell 60),
             rounded to two decimals (cell 62).

The notebook submits two models; cell 66 picks the XGBoost one, so that is carried over
(21.10/1); the linear regression (cells 51–56) is not. The author's split for early
stopping has no seed (cell 46): it is drawn with the model seed (decision 01.11/a).
Airport coordinates and the city's bounding box are typed in by the author (cells 21, 34).

Behaviour on today's libraries (20.10/7), the same patches the E71 check gives the original:
xgboost 2+ names reg:linear reg:squarederror and dropped ntree_limit, so the prediction takes
iteration_range up to best_iteration + 1, which is best_ntree_limit for one tree per round.

Not carried over: listing of the input folder, describe/head, plots and the correlation
heatmap (cells 5, 7, 13–17, 19, 23, 37–40, 44–45), the scaler left commented out (cell 48),
the training-set RMSE and scores (cells 51–52), the submission file (cells 55–56, 65–67).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric RMSE of
the rounded predictions.

Data: the competition's training frame as check-data built it (E65), 100 000 rows,
cached as <data_dir>/frame.parquet on first load.
"""

import os
from math import atan2, cos, radians, sin, sqrt
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "danpavlov/ny-taxi-fare-comprehensive-and-simple-analysis"
COMPETITION = "new-york-city-taxi-fare-prediction"
TASK = "regression"
TARGET = "fare_amount"
METRIC = "rmse"
MSS_COLUMNS = ("pickup_datetime", "dropoff_longitude", "dropoff_latitude")  # 20.10/4
# The booster's settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "min_child_weight")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
TYPES = {'fare_amount': 'float32',
         'pickup_longitude': 'float32',
         'pickup_latitude': 'float32',
         'dropoff_longitude': 'float32',
         'dropoff_latitude': 'float32',
         'passenger_count': 'uint8'}


def _as_author_reads(train: pd.DataFrame) -> pd.DataFrame:
    return train.astype(TYPES)


def _clean(train: pd.DataFrame) -> pd.DataFrame:
    train = train.dropna()
    train = train[train['fare_amount'] > 0]
    train = train[train['pickup_longitude'] < -72]
    train = train[(train['pickup_latitude'] > 40) & (train['pickup_latitude'] < 44)]
    train = train[train['dropoff_longitude'] < -72]
    train = train[(train['dropoff_latitude'] > 40) & (train['dropoff_latitude'] < 44)]
    train = train[(train['passenger_count'] > 0) & (train['passenger_count'] < 10)]
    return train


def quick_dist_calc(df: pd.DataFrame) -> None:
    R = 6373.0
    for i, row in df.iterrows():
        lat1 = radians(row['pickup_latitude'])
        lon1 = radians(row['pickup_longitude'])
        lat2 = radians(row['dropoff_latitude'])
        lon2 = radians(row['dropoff_longitude'])
        dlon = lon2 - lon1
        dlat = lat2 - lat1
        a = sin(dlat / 2)**2 + cos(lat1) * cos(lat2) * sin(dlon / 2)**2
        c = 2 * atan2(sqrt(a), sqrt(1 - a))
        df.at[i, 'distance'] = R * c


def sphere_dist(pickup_lat: Any, pickup_lon: Any, dropoff_lat: Any, dropoff_lon: Any) -> Any:
    R_earth = 6371
    pickup_lat, pickup_lon, dropoff_lat, dropoff_lon = map(np.radians,
                                                           [pickup_lat, pickup_lon,
                                                            dropoff_lat, dropoff_lon])
    dlat = dropoff_lat - pickup_lat
    dlon = dropoff_lon - pickup_lon
    a = np.sin(dlat/2.0)**2 + np.cos(pickup_lat) * np.cos(dropoff_lat) * np.sin(dlon/2.0)**2
    return 2 * R_earth * np.arcsin(np.sqrt(a))


def add_airport_dist(dataset: pd.DataFrame) -> pd.DataFrame:
    jfk_coord = (40.639722, -73.778889)
    ewr_coord = (40.6925, -74.168611)
    lga_coord = (40.77725, -73.872611)
    pickup_lat = dataset['pickup_latitude']
    dropoff_lat = dataset['dropoff_latitude']
    pickup_lon = dataset['pickup_longitude']
    dropoff_lon = dataset['dropoff_longitude']
    pickup_jfk = sphere_dist(pickup_lat, pickup_lon, jfk_coord[0], jfk_coord[1])
    dropoff_jfk = sphere_dist(jfk_coord[0], jfk_coord[1], dropoff_lat, dropoff_lon)
    pickup_ewr = sphere_dist(pickup_lat, pickup_lon, ewr_coord[0], ewr_coord[1])
    dropoff_ewr = sphere_dist(ewr_coord[0], ewr_coord[1], dropoff_lat, dropoff_lon)
    pickup_lga = sphere_dist(pickup_lat, pickup_lon, lga_coord[0], lga_coord[1])
    dropoff_lga = sphere_dist(lga_coord[0], lga_coord[1], dropoff_lat, dropoff_lon)
    dataset['jfk_dist'] = pd.concat([pickup_jfk, dropoff_jfk], axis=1).min(axis=1)
    dataset['ewr_dist'] = pd.concat([pickup_ewr, dropoff_ewr], axis=1).min(axis=1)
    dataset['lga_dist'] = pd.concat([pickup_lga, dropoff_lga], axis=1).min(axis=1)
    return dataset


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 27–35, 43, 47: nothing is fitted, every part is computed on its own rows."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        quick_dist_calc(df)
        df['pickup_datetime'] = df['pickup_datetime'].str.replace(" UTC", "")
        df['pickup_datetime'] = pd.to_datetime(df['pickup_datetime'], format='%Y-%m-%d %H:%M:%S')
        df["hour"] = df.pickup_datetime.dt.hour
        df["weekday"] = df.pickup_datetime.dt.weekday
        df["month"] = df.pickup_datetime.dt.month
        df["year"] = df.pickup_datetime.dt.year
        df = add_airport_dist(df)
        return df.drop(['key', 'pickup_datetime'], axis=1)


class EarlyStoppedXGB(RegressorMixin, BaseEstimator):
    """Cells 46, 59–60: xgb.train stopping early on a fifth of the rows it is given."""

    def __init__(self, num_boost_round: int = 400, early_stopping_rounds: int = 30,
                 max_depth: int = 6, min_child_weight: float = 1, random_state: int = 0) -> None:
        self.num_boost_round = num_boost_round
        self.early_stopping_rounds = early_stopping_rounds
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "EarlyStoppedXGB":
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=self.random_state)
        dtrain = xgb.DMatrix(X_train, label=y_train)
        dtest = xgb.DMatrix(X_test, label=y_test)
        params = {'objective': 'reg:squarederror', 'eval_metric': 'rmse', 'nthread': N_JOBS,
                  'max_depth': self.max_depth, 'min_child_weight': self.min_child_weight}
        self.booster_ = xgb.train(params=params, dtrain=dtrain,
                                  num_boost_round=self.num_boost_round,
                                  early_stopping_rounds=self.early_stopping_rounds,
                                  evals=[(dtest, 'test')], verbose_eval=False)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        best = self.booster_.best_iteration + 1
        return self.booster_.predict(xgb.DMatrix(X), iteration_range=(0, best))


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
    train = _clean(_as_author_reads(frame.loc[~test]))
    held = frame.loc[test]
    pipeline.fit(train.drop(columns=[TARGET]), train[TARGET])
    predictions = np.round(pipeline.predict(held.drop(columns=[TARGET])), decimals=2)
    metric = float(np.sqrt(np.mean((held[TARGET].to_numpy() - predictions) ** 2)))
    return RunResult(metric, frame.index[test].to_numpy(), predictions)
