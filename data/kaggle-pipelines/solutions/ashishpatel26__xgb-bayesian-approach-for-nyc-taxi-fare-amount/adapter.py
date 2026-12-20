"""CES adapter: Kaggle kernel ashishpatel26/xgb-bayesian-approach-for-nyc-taxi-fare-amount (E70, 06.11.2026).

new-york-city-taxi-fare-prediction: the fare of a taxi ride. The notebook's XGBoost model
re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell numbers are
those of xgb-bayesian-approach-for-nyc-taxi-fare-amount.ipynb.

  training rows — every gap filled with 0 (cell 11), rows with a latitude outside ±90 or a
             longitude outside ±180 dropped (cell 25); the first two million rows of
             cell 3 (nrows) are more than our training part holds, so all of it is read.
  features — the geodesic distance in km between pickup and dropoff (cells 27, 29), the
             four coordinates dropped (cells 28, 30); year, month, day, weekday, hour,
             week, day of year, week of year and quarter of `key` parsed as a date with
             errors='coerce' (cells 13, 14, 33, 35); the eleven columns of cell 37
             (passenger_count, distance and the nine date parts).
  model    — a tenth of the training rows held out by train_test_split (cell 40, unseeded:
             here the run's seed, 01.11 a) and only printed on; xgb.train with the
             hand-typed parameters of cell 46 (colsample_bytree 1, eta 0.1, gamma 0.001,
             max_delta_step 10, max_depth 12, min_child_weight 20, subsample 1) and 250
             rounds on the other nine tenths (cell 47); its prediction of the test rows
             (cell 49) is the submission (cell 50). xgboost's default seed 0 is replaced
             by the run's seed; with subsample and colsample_bytree 1 it draws nothing
             (from reading the parameters), so the seed acts through the split.
  holdout  — the four coordinates' gaps filled with 0 before the distance (02.11 e: the
             author fills only the training rows, and geopy refuses a missing coordinate;
             one holdout row has no dropoff), then the same features.

Not carried over: the commented-out Bayesian search (cells 43–45; its result is typed into
cell 46), EDA, printed shares and counts (cells 6–10, 17, 20, 23, 24, 31, 34, 39), plots
(cells 16, 21, 22, 48), the printed validation and training RMSE (cell 47) and the
submission file (cell 50), which writes the prediction to a column "Target" beside the
sample's constant fare_amount (02.11 e: the prediction is what is carried over).

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
geopy 2 has no VincentyDistance (removed in geopy 2.0), so the distance is
geopy.distance.geodesic (Karney's method on the same WGS-84 ellipsoid).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric RMSE
(the competition's), predictions are the fares.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import geopy.distance
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "ashishpatel26/xgb-bayesian-approach-for-nyc-taxi-fare-amount"
COMPETITION = "new-york-city-taxi-fare-prediction"
TASK = "regression"
TARGET = "fare_amount"
METRIC = "rmse"
MSS_COLUMNS = ("pickup_datetime", "dropoff_longitude", "dropoff_latitude")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
COORDS = ['pickup_longitude', 'pickup_latitude', 'dropoff_longitude', 'dropoff_latitude']
COLUMN_LIST = ['passenger_count', 'distance', 'year', 'month', 'day', 'day of week', 'hour', 'week',
               'day_of_year', 'week_of_year', 'quarter']
PARAMS = {'colsample_bytree': 1.0,
          'eta': 0.1,
          'gamma': 0.001,
          'max_delta_step': 10.0,
          'max_depth': 12,
          'min_child_weight': 20.0,
          'subsample': 1.0}
NUM_BOOST_ROUND = 250


def _features(df: pd.DataFrame) -> pd.DataFrame:
    """Cells 13/14, 27–30 and 33/35, in the author's order."""
    df = df.copy()
    df['key2'] = pd.to_datetime(df['key'], errors='coerce')
    df['distance'] = df[COORDS].apply(
        lambda x: geopy.distance.geodesic((x['pickup_latitude'], x['pickup_longitude']),
                                          (x['dropoff_latitude'], x['dropoff_longitude'])).km,
        axis=1)
    df = df.drop(COORDS, axis=1)
    df['year'] = df['key2'].apply(lambda x: x.year)
    df['month'] = df['key2'].apply(lambda x: x.month)
    df['day'] = df['key2'].apply(lambda x: x.day)
    df['day of week'] = df['key2'].apply(lambda x: x.weekday())
    df['hour'] = df['key2'].apply(lambda x: x.hour)
    df["week"] = df['key2'].apply(lambda x: x.week)
    df['day_of_year'] = df['key2'].apply(lambda x: x.dayofyear)
    df['week_of_year'] = df['key2'].apply(lambda x: x.weekofyear)
    df['quarter'] = df['key2'].apply(lambda x: x.quarter)
    return df


def _valid_coordinates(df: pd.DataFrame) -> pd.Series:
    """Cell 25: latitudes within ±90 and longitudes within ±180."""
    keep = ~((df['pickup_latitude'] > 90) | (df['pickup_latitude'] < -90))
    keep &= ~((df['dropoff_latitude'] > 90) | (df['dropoff_latitude'] < -90))
    keep &= ~((df['pickup_longitude'] > 180) | (df['pickup_longitude'] < -180))
    keep &= ~((df['dropoff_longitude'] > 180) | (df['dropoff_longitude'] < -180))
    return keep


class AuthorXGB(RegressorMixin, BaseEstimator):
    """Cells 11, 25, 37–47 on the training rows; cells 14, 29–30, 35, 38, 49 on new rows."""

    def __init__(self, num_boost_round: int = NUM_BOOST_ROUND, random_state: int = 0) -> None:
        self.num_boost_round = num_boost_round
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "AuthorXGB":
        train = X.assign(**{TARGET: np.asarray(y)}).fillna(0)
        train = train[_valid_coordinates(train)]
        train = _features(train)
        y_train_ = train[TARGET]
        X_train_ = train[COLUMN_LIST]
        X_fit, X_val, y_fit, y_val = train_test_split(
            X_train_, y_train_, test_size=0.1, random_state=self.random_state)
        params = {**PARAMS, 'seed': self.random_state, 'nthread': N_JOBS}
        self.booster_ = xgb.train(params, xgb.DMatrix(X_fit, label=y_fit),
                                  num_boost_round=self.num_boost_round)
        self.validation_rmse_ = float(np.sqrt(mean_squared_error(
            y_val, self.booster_.predict(xgb.DMatrix(X_val)))))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        test = X.copy()
        test[COORDS] = test[COORDS].fillna(0)
        X_test = _features(test)[COLUMN_LIST]
        return self.booster_.predict(xgb.DMatrix(X_test))


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("model", AuthorXGB())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    predictions = pipeline.predict(features.loc[test])
    metric = float(np.sqrt(mean_squared_error(frame.loc[test, TARGET], predictions)))
    return RunResult(metric, frame.index[test].to_numpy(), predictions)
