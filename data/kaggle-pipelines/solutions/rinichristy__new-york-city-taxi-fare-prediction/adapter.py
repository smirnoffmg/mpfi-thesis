"""CES adapter: Kaggle kernel rinichristy/new-york-city-taxi-fare-prediction (E70, 02.11.2026).

new-york-city-taxi-fare-prediction: the fare of a taxi ride. The notebook's gradient
boosting model re-expressed as a scikit-learn Pipeline; the notebook is not executed.
Cell numbers are those of new-york-city-taxi-fare-prediction.ipynb.

  features — row by row, on training and holdout rows alike (cells 21, 24, 33, 120, 122):
             pickup_datetime parsed; hour, day of month (pickup_date), month and day of
             week (pickup_day) of the pickup; the haversine distance pickup→dropoff (km)
             and its log(1 + d). The model's columns are those cell 122 keeps, in the
             author's order: the four coordinates, passenger_count, pickup_hour,
             pickup_date, pickup_month, pickup_day, haversine_distance_log.
  model    — the author's treatment of the training rows, which needs the fare and so
             sits in the model step: rows with a gap dropped (cell 18), negative fares
             set to 0.1 (cell 19), rows with distance 0 or ≥ 8 km dropped (cell 60),
             rows outside latitude (40.6, 40.9) and longitude (−74.05, −73.7) for pickup
             and dropoff dropped (cell 71). Then cell 123: StandardScaler fitted on all
             remaining rows, a 30 % split of them set aside (train_test_split), and
             cell 147: GradientBoostingRegressor with default settings fitted on the
             other 70 %. The holdout is scaled with the same scaler and predicted
             (cell 148).

The notebook writes one submission file (cell 149), that of the gradient boosting of
cells 147–148, so that model is carried over (21.10/1). The author seeds neither the
split of cell 123 nor the boosting; both take the model seed here (01.11 (a)); the
original's E71 runs fix them at 0 (author's run) and 1 (noise run).

Behaviour on today's libraries (20.10/7): cell 19 writes through a chained assignment
(`df['fare_amount'][mask] = 0.1`), which changed the frame in the author's pandas and
does nothing under pandas 3 copy-on-write; here, as in the original's compatibility
patch, it is a .loc assignment. Holdout row with no dropoff point: its distance and the
log are NaN, which GradientBoostingRegressor.predict refuses; the scaled holdout matrix
takes nan_to_num (0, the training mean) in both the adapter and the original (02.11 (e)).

Not carried over: EDA, plots and printouts (cells 8–16, 30–80), the other distance
methods shown (cells 30–41, not used by the model), VIF (cell 75), the first feature set
and its cross-validated model comparison (cells 85–117), the CV of a ridge model in cell
123 (coefficients only), the other models with their submission frames (cells 129–145),
the evaluation function on the author's 30 % (cell 127) and the LightGBM on fare minus
base fare (cells 150–153), whose submission is never written. base_fare and fare
(cells 26–27) feed only that last model and are dropped by cell 122. The author reads
the first 25 000 rows of train.csv; here the competition frame of `check-data`.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
RMSE (the competition's), predictions are fares.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn import preprocessing
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "rinichristy/new-york-city-taxi-fare-prediction"
COMPETITION = "new-york-city-taxi-fare-prediction"
TASK = "regression"
TARGET = "fare_amount"
METRIC = "rmse"
MSS_COLUMNS = ("pickup_datetime", "dropoff_longitude", "dropoff_latitude")  # 20.10/4
# The boosting is built inside the wrapper after the author's cleaning; mpfi moves these by name (PPS).
MODEL_PARAMS = ("max_depth", "n_estimators")
SPLIT_SEED = kaggle.SPLIT_SEED

MODEL_COLUMNS = ['pickup_longitude', 'pickup_latitude', 'dropoff_longitude', 'dropoff_latitude',
                 'passenger_count', 'pickup_hour', 'pickup_date', 'pickup_month', 'pickup_day',
                 'haversine_distance_log']


def haversine_distance(lat1: Any, lng1: Any, lat2: Any, lng2: Any) -> Any:
    lat1, lng1, lat2, lng2 = map(np.radians, (lat1, lng1, lat2, lng2))
    AVG_EARTH_RADIUS = 6371  # in km
    lat = lat2 - lat1
    lng = lng2 - lng1
    d = np.sin(lat * 0.5) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(lng * 0.5) ** 2
    return 2 * AVG_EARTH_RADIUS * np.arcsin(np.sqrt(d))


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 21, 24, 33, 120: pickup time parts, haversine distance and its log."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        df['pickup_datetime'] = pd.to_datetime(df.pickup_datetime)
        df.loc[:, 'pickup_hour'] = df['pickup_datetime'].dt.hour
        df.loc[:, 'pickup_date'] = df['pickup_datetime'].dt.day
        df.loc[:, 'pickup_month'] = df['pickup_datetime'].dt.month
        df.loc[:, 'pickup_day'] = df['pickup_datetime'].dt.dayofweek
        df['haversine_distance'] = haversine_distance(df['pickup_latitude'].values,
                                                      df['pickup_longitude'].values,
                                                      df['dropoff_latitude'].values,
                                                      df['dropoff_longitude'].values)
        df['haversine_distance_log'] = np.log(df['haversine_distance'].values + 1)
        return df


def author_cleaning(df: pd.DataFrame) -> pd.DataFrame:
    """Cells 18, 19, 60, 71 on the training rows, fare included."""
    df = df.dropna(axis=0)
    df.loc[df['fare_amount'] < 0, 'fare_amount'] = 0.1
    df = df.loc[(df['haversine_distance'] != 0) & (df['haversine_distance'] < 8)]
    df = df.loc[(df.pickup_latitude > 40.6) & (df.pickup_latitude < 40.9)]
    df = df.loc[(df.dropoff_latitude > 40.6) & (df.dropoff_latitude < 40.9)]
    df = df.loc[(df.dropoff_longitude > -74.05) & (df.dropoff_longitude < -73.7)]
    df = df.loc[(df.pickup_longitude > -74.05) & (df.pickup_longitude < -73.7)]
    return df


class AuthorBoosting(RegressorMixin, BaseEstimator):
    """Cells 18–71 (cleaning), 123 (scaler, 70/30 split) and 147 (default boosting)."""

    def __init__(self, random_state: int = 0, max_depth: int = 3, n_estimators: int = 100) -> None:
        self.random_state = random_state
        self.max_depth = max_depth
        self.n_estimators = n_estimators

    def fit(self, X: pd.DataFrame, y: Any) -> "AuthorBoosting":
        df = author_cleaning(X.assign(fare_amount=np.asarray(y, dtype=float)))
        self.scaler_ = preprocessing.StandardScaler()
        features = self.scaler_.fit(df[MODEL_COLUMNS]).transform(df[MODEL_COLUMNS])
        X_train, _, y_train, _ = train_test_split(features, df['fare_amount'], test_size=0.3,
                                                  random_state=self.random_state)
        self.model_ = GradientBoostingRegressor(random_state=self.random_state,
                                                max_depth=self.max_depth,
                                                n_estimators=self.n_estimators)
        self.model_.fit(X_train, y_train)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(np.nan_to_num(self.scaler_.transform(X[MODEL_COLUMNS])))


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", AuthorBoosting())])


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
