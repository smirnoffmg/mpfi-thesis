"""CES adapter: Kaggle kernel sandeepkumar121995/eda-data-cleaning-xg-boost (E70).

new-york-city-taxi-fare-prediction: the fare of a New York taxi ride, scored by RMSE.
The notebook's XGBoost model re-expressed as a scikit-learn Pipeline; the notebook is
not executed. Cell numbers are those of eda-data-cleaning-xg-boost.ipynb.

  features — row by row, nothing fitted (cells 41-47, 69): pickup_datetime cut to the
             minute and read as UTC; hour, month, year and weekday; haversine distance
             in miles; distances of pickup and dropoff to JFK, EWR and LaGuardia with the
             coordinates the author typed in (cell 47); key and pickup_datetime dropped.
  model    — training filters (cells 6, 9, 38, 50, 53, 56, 59): fare >= 0, no missing
             value, all four coordinates inside BB = (-74.5, -72.8, 40.5, 41.8), not
             (distance 0 and fare 0), fare != 0, fare >= 2.5, passenger_count < 7; the
             test rows are not filtered, as in the notebook. Then a 20 % split with
             random_state 42 (cell 71) and xgb.train (cells 74-75): max_depth 7, gamma 0,
             eta 0.03, subsample 1, colsample_bytree 0.9, reg:linear, rmse, up to 5000
             rounds, stopping after 10 on the split; prediction at the best iteration
             (cell 76).

The author sets no xgboost seed (library default 0); the library default seed is
replaced by the run seed. The split seed 42 stays fixed. Behaviour on today's libraries
(20.10/7), the same as the E71 check gives the original: best_ntree_limit is gone in
xgboost 2+, the prediction takes iteration_range (0, best_iteration + 1); reg:linear
still runs (deprecated alias of reg:squarederror); 'silent' is dropped (unused).
Not carried over: displays and plots that feed nothing into the model (cells 3, 4, 7,
10-27, 31, 33, 35-36 - the test's coordinate range, BB itself is typed in cell 38 - 49,
52, 55, 58, 60-68, 78); the drop of fares above 100 over less than a mile (cell 67) is
commented out by the author; the submission file (cell 77) - its predictions are what
run returns.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), 20 % of
the 100 000-row frame, RMSE.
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

NAME = "sandeepkumar121995/eda-data-cleaning-xg-boost"
COMPETITION = "new-york-city-taxi-fare-prediction"
TASK = "regression"
TARGET = "fare_amount"
METRIC = "rmse"
MSS_COLUMNS = ("pickup_datetime", "dropoff_longitude", "dropoff_latitude")  # 20.10/4
MODEL_PARAMS = ("max_depth", "eta")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

BB = (-74.5, -72.8, 40.5, 41.8)
JFK = (-73.7781, 40.6413)
EWR = (-74.1745, 40.6895)
LGR = (-73.8740, 40.7769)
PARAMS = {
    'max_depth': 7,
    'gamma': 0,
    'eta': .03,
    'subsample': 1,
    'colsample_bytree': 0.9,
    'objective': 'reg:linear',
    'eval_metric': 'rmse',
}  # cell 74; 'silent' left out: xgboost 3 ignores it


def _distance(lat1: Any, lon1: Any, lat2: Any, lon2: Any) -> Any:
    p = 0.017453292519943295
    a = 0.5 - np.cos((lat2 - lat1) * p) / 2 + np.cos(lat1 * p) * np.cos(lat2 * p) * (1 - np.cos((lon2 - lon1) * p)) / 2
    return 0.6213712 * 12742 * np.arcsin(np.sqrt(a))


def _time_features(df: pd.DataFrame) -> pd.DataFrame:
    df['pickup_datetime'] = df['pickup_datetime'].str.slice(0, 16)
    df['pickup_datetime'] = pd.to_datetime(df['pickup_datetime'], utc=True, format='%Y-%m-%d %H:%M')
    df['hour_of_day'] = df.pickup_datetime.dt.hour
    df['month'] = df.pickup_datetime.dt.month
    df["year"] = df.pickup_datetime.dt.year
    df["weekday"] = df.pickup_datetime.dt.weekday
    return df


def _airports(data: pd.DataFrame) -> pd.DataFrame:
    for name, (lon, lat) in (('jfk', JFK), ('ewr', EWR), ('lgr', LGR)):
        data[f'pickup_distance_to_{name}'] = _distance(lat, lon, data['pickup_latitude'], data['pickup_longitude'])
        data[f'dropoff_distance_to_{name}'] = _distance(lat, lon, data['dropoff_latitude'], data['dropoff_longitude'])
    return data


class TaxiFeatures(BaseEstimator, TransformerMixin):
    """Cells 41-47 and 69, row by row; nothing is fitted."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "TaxiFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = _time_features(X.copy())
        df['distance_miles'] = _distance(df.pickup_latitude, df.pickup_longitude,
                                         df.dropoff_latitude, df.dropoff_longitude)
        df = _airports(df)
        return df.drop(columns=['key', 'pickup_datetime'])


def _keep(X: pd.DataFrame, y: pd.Series) -> np.ndarray:
    """Training filters of cells 6, 9, 38, 50, 53, 56 and 59."""
    keep = (y >= 0) & X.notna().all(axis=1) & y.notna()
    keep &= ((X.pickup_longitude >= BB[0]) & (X.pickup_longitude <= BB[1])
             & (X.pickup_latitude >= BB[2]) & (X.pickup_latitude <= BB[3])
             & (X.dropoff_longitude >= BB[0]) & (X.dropoff_longitude <= BB[1])
             & (X.dropoff_latitude >= BB[2]) & (X.dropoff_latitude <= BB[3]))
    keep &= ~((X['distance_miles'] == 0) & (y == 0))
    keep &= y != 0
    keep &= ~(y < 2.5)
    keep &= ~(X.passenger_count >= 7)
    return keep.to_numpy()


class AuthorXGB(RegressorMixin, BaseEstimator):
    """Cells 71-76: xgb.train stopping after 10 rounds on a 20 % split (random_state 42)."""

    def __init__(self, max_depth: int = 7, eta: float = 0.03, valid_seed: int = 42,
                 random_state: int = 0) -> None:
        self.max_depth = max_depth
        self.eta = eta
        self.valid_seed = valid_seed
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "AuthorXGB":
        y = pd.Series(np.asarray(y, dtype=float), index=X.index)
        keep = _keep(X, y)
        X_train, X_test, y_train, y_test = train_test_split(
            X[keep], y[keep], test_size=0.2, random_state=self.valid_seed)
        params = {**PARAMS, 'max_depth': self.max_depth, 'eta': self.eta,
                  'seed': self.random_state, 'nthread': N_JOBS}
        matrix_train = xgb.DMatrix(X_train, label=y_train)
        matrix_test = xgb.DMatrix(X_test, label=y_test)
        self.booster_ = xgb.train(params=params, dtrain=matrix_train, num_boost_round=5000,
                                  early_stopping_rounds=10, evals=[(matrix_test, 'test')],
                                  verbose_eval=False)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.booster_.predict(xgb.DMatrix(X), iteration_range=(0, self.booster_.best_iteration + 1))


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", TaxiFeatures()), ("model", AuthorXGB())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    predicted = np.asarray(pipeline.predict(features.loc[test]), dtype=float)
    metric = float(np.sqrt(mean_squared_error(frame.loc[test, TARGET], predicted)))
    return RunResult(metric, frame.index[test].to_numpy(), predicted)
