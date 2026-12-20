"""CES adapter: Kaggle kernel gunbl4d3/xgboost-ing-taxi-fares (E70, 04.11.2026).

new-york-city-taxi-fare-prediction: the fare of a taxi ride from its pickup time, its
pickup and dropoff coordinates and the passenger count. The notebook's XGBoost model
re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell numbers are
those of xgboost-ing-taxi-fares.ipynb.

  filter   — training rows only (`run`): rows with a missing value dropped (cell 6) and
             the author's bounds kept (cell 11): fare_amount > 0, longitudes in (-80, -70),
             latitudes in (35, 45), passenger_count in (0, 10). The holdout is not
             filtered: the author predicts every test row as it is (cell 21).
  features — hour, day, month, weekday and year of pickup_datetime; the shortest
             haversine distance of the pickup or the dropoff to JFK, EWR and LGA; the
             haversine distance of the ride (cell 13); key and pickup_datetime dropped
             (cells 15, 21). Stateless, applied row by row.
  model    — xgb.train with max_depth 8, eta 0.03, subsample 1, colsample_bytree 0.8,
             objective reg:linear, eval_metric rmse (cell 18), up to 5000 rounds, stopping
             after 10 on the RMSE of a 1 % split of the filtered training rows
             (train_test_split, random_state 0, fixed by the author; cells 17, 19);
             prediction with the trees up to the best iteration (cell 21), rounded to two
             decimals as the submission writes it (cell 22).

Choices the author made on the full Kaggle train and typed in (04.11 j): the bounds of
cell 11 (chosen from describe() and scatter plots of cells 9–10), the airport coordinates
of cell 13, the hyperparameters of cell 18 ("Result of tuning with CV"). xgboost's default
seed (0) is replaced by the run seed. The objective reg:linear is the old name of
reg:squarederror; xgboost 3 still takes it (the original runs with it). ntree_limit=
best_ntree_limit is iteration_range=(0, best_iteration + 1) in xgboost 2+ (20.10/7).

Not carried over: listing ../input (cell 0), null counts, head, describe and scatter
plots (cells 4, 8, 9), the grid search of cell 18, switched off by the author (CV=False),
the 'silent' parameter (logging only; xgboost 3 ignores it), the training log of each
round, and the submission file (cell 22).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric RMSE
of the rounded predictions, as the competition scores them.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "gunbl4d3/xgboost-ing-taxi-fares"
COMPETITION = "new-york-city-taxi-fare-prediction"
TASK = "regression"
TARGET = "fare_amount"
METRIC = "rmse"
MSS_COLUMNS = ("pickup_datetime", "dropoff_longitude", "dropoff_latitude")  # 20.10/4
# The booster settings live inside the wrapper's params; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "eta")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

PARAMS = {
    'subsample': 1,
    'colsample_bytree': 0.8,
    'objective': 'reg:linear',
    'eval_metric': 'rmse',
}
JFK = (40.639722, -73.778889)
EWR = (40.6925, -74.168611)
LGA = (40.77725, -73.872611)


def sphere_dist(pickup_lat: Any, pickup_lon: Any, dropoff_lat: Any, dropoff_lon: Any) -> Any:
    R_earth = 6371
    pickup_lat, pickup_lon, dropoff_lat, dropoff_lon = map(
        np.radians, [pickup_lat, pickup_lon, dropoff_lat, dropoff_lon])
    dlat = dropoff_lat - pickup_lat
    dlon = dropoff_lon - pickup_lon
    a = np.sin(dlat / 2.0) ** 2 + np.cos(pickup_lat) * np.cos(dropoff_lat) * np.sin(dlon / 2.0) ** 2
    return 2 * R_earth * np.arcsin(np.sqrt(a))


def add_airport_dist(dataset: pd.DataFrame) -> pd.DataFrame:
    pickup_lat = dataset['pickup_latitude']
    dropoff_lat = dataset['dropoff_latitude']
    pickup_lon = dataset['pickup_longitude']
    dropoff_lon = dataset['dropoff_longitude']
    for name, coord in (('jfk_dist', JFK), ('ewr_dist', EWR), ('lga_dist', LGA)):
        pickup = sphere_dist(pickup_lat, pickup_lon, coord[0], coord[1])
        dropoff = sphere_dist(coord[0], coord[1], dropoff_lat, dropoff_lon)
        dataset[name] = pd.concat([pickup, dropoff], axis=1).min(axis=1)
    return dataset


def add_datetime_info(dataset: pd.DataFrame) -> pd.DataFrame:
    dataset['pickup_datetime'] = pd.to_datetime(dataset['pickup_datetime'], format="%Y-%m-%d %H:%M:%S UTC")
    dataset['hour'] = dataset.pickup_datetime.dt.hour
    dataset['day'] = dataset.pickup_datetime.dt.day
    dataset['month'] = dataset.pickup_datetime.dt.month
    dataset['weekday'] = dataset.pickup_datetime.dt.weekday
    dataset['year'] = dataset.pickup_datetime.dt.year
    return dataset


def clean_mask(df: pd.DataFrame, y: pd.Series) -> pd.Series:
    """Cells 6 and 11 on the training rows: no missing value, the author's bounds."""
    return (df.notna().all(axis=1) & y.notna() & (y > 0) &
            (df.pickup_longitude > -80) & (df.pickup_longitude < -70) &
            (df.pickup_latitude > 35) & (df.pickup_latitude < 45) &
            (df.dropoff_longitude > -80) & (df.dropoff_longitude < -70) &
            (df.dropoff_latitude > 35) & (df.dropoff_latitude < 45) &
            (df.passenger_count > 0) & (df.passenger_count < 10))


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 13, 15 and 21: date parts, airport distances, ride distance."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = add_airport_dist(add_datetime_info(X.copy()))
        df['distance'] = sphere_dist(df['pickup_latitude'], df['pickup_longitude'],
                                     df['dropoff_latitude'], df['dropoff_longitude'])
        return df.drop(columns=['key', 'pickup_datetime'], errors='ignore')


class EarlyStoppedXGB(RegressorMixin, BaseEstimator):
    """Cells 17–21: xgb.train stopping on a 1 % split (random_state 0) of the rows it is given."""

    def __init__(self, params: dict[str, Any] | None = None, max_depth: int = 8, eta: float = 0.03,
                 num_boost_round: int = 5000, stopping_rounds: int = 10, valid_seed: int = 0,
                 random_state: int = 0) -> None:
        self.params = params
        self.max_depth = max_depth
        self.eta = eta
        self.num_boost_round = num_boost_round
        self.stopping_rounds = stopping_rounds
        self.valid_seed = valid_seed
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "EarlyStoppedXGB":
        x_train, x_test, y_train, y_test = train_test_split(
            X, y, random_state=self.valid_seed, test_size=0.01)
        params = {'max_depth': self.max_depth, 'eta': self.eta, **(self.params or {}),
                  'seed': self.random_state, 'nthread': N_JOBS}
        matrix_train = xgb.DMatrix(x_train, label=y_train)
        matrix_test = xgb.DMatrix(x_test, label=y_test)
        self.booster_ = xgb.train(params=params, dtrain=matrix_train,
                                  num_boost_round=self.num_boost_round,
                                  early_stopping_rounds=self.stopping_rounds,
                                  evals=[(matrix_test, 'test')], verbose_eval=False)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        prediction = self.booster_.predict(
            xgb.DMatrix(X), iteration_range=(0, self.booster_.best_iteration + 1))
        return prediction.round(2)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", EarlyStoppedXGB(dict(PARAMS)))])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    train, held = frame.loc[~test], frame.loc[test]
    features, y = train.drop(columns=[TARGET]), train[TARGET]
    keep = clean_mask(features, y)
    pipeline.fit(features.loc[keep], y.loc[keep])
    predicted = pipeline.predict(held.drop(columns=[TARGET]))
    metric = float(np.sqrt(mean_squared_error(held[TARGET], predicted)))
    return RunResult(metric, held.index.to_numpy(), predicted)
