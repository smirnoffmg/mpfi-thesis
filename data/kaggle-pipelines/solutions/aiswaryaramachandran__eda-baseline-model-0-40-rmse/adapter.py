"""CES adapter: Kaggle kernel aiswaryaramachandran/eda-baseline-model-0-40-rmse (E70, 03.11.2026).

nyc-taxi-trip-duration: the duration of a taxi trip in seconds. The notebook's random
forest re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell numbers
are those of eda-baseline-model-0-40-rmse.ipynb.

  features — the author's feature code, kept as written (`AuthorFeatures`): pickup_datetime
             parsed (cells 3, 85), its day, hour and day of week (cells 11, 85; days coded
             Sunday 0 … Saturday 6, cells 93–94), the four coordinates rounded to three
             places (cells 13, 85), haversine distance on the raw coordinates with R 6373
             (cells 15–16), bearing on the rounded ones (cells 62–63), and the pickup and
             dropoff neighbourhood from KMeans(n_clusters=8, random_state=0) fitted on the
             pickup and dropoff coordinates of train and test stacked in that order
             (cell 73). Like the author's KMeans, the step is fitted on every row at once:
             the training part first, the holdout after (`first_part` rows); no target is
             used. Text columns with at most two values in the training part
             (store_and_fwd_flag) are label encoded on it (cells 96–97). The frame goes
             through CSV and back (cells 95, 97), as the author's does, and the columns of
             cells 88 and 97 are dropped, leaving the fourteen of FEATURES in the author's
             order.
  model    — RandomForestRegressor(n_estimators=100, random_state=42 → model seed),
             defaults otherwise (cells 106–107), on log(trip_duration) (cell 90) as
             read back from the author's CSV (cells 95, 97; the text round trip moves 1 %
             of the logs by one ulp, `log_through_csv`), predictions exp() back to
             seconds (cell 109). It is fitted on 75 % of the
             training part: train_test_split(test_size=0.25, random_state=42) of cells
             98–99, the author's fixed seed, kept in every run; the other 25 % only scores
             the author's validation (cell 108).

Not carried over: EDA, statistics, maps and plots (cells 5–80 except the feature lines
above; the folium heatmaps, the outlier tables, average speed of cell 79, which cell 88
drops), the linear regression and its submission (cells 101–104; the random forest is the
last submission, 21.10/1), the validation scores (cells 103, 108) and the submission
files. dropoff_datetime is not in the competition frame (TRAIN_ONLY); the author only
derives dropoff date, day, hour and day of week from it (cells 3, 11) and drops them
unused (cell 88). The Imputer of cell 98 is switched off by the author (imputation=False).

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
KMeans takes today's default n_init ('auto', one k-means++ start; 10 in the author's
sklearn); the label encoding looks for object columns, as pandas read text in 2018.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
RMSLE, the competition's own; predictions are durations in seconds.
"""

import calendar
import io
import os
from math import atan2, cos, radians, sin, sqrt
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn import preprocessing
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_log_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "aiswaryaramachandran/eda-baseline-model-0-40-rmse"
COMPETITION = "nyc-taxi-trip-duration"
TASK = "regression"
TARGET = "trip_duration"
METRIC = "rmsle"
MSS_COLUMNS = ("pickup_longitude", "dropoff_latitude", "pickup_latitude")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED
AUTHOR_SPLIT_SEED = 42

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

FEATURES = ['vendor_id', 'passenger_count', 'store_and_fwd_flag', 'pickup_day',
            'pickup_hour', 'pickup_day_of_week', 'pickup_latitude_round3',
            'pickup_longitude_round3', 'dropoff_latitude_round3',
            'dropoff_longitude_round3', 'trip_distance', 'bearing',
            'pickup_neighbourhood', 'dropoff_neighbourhood']


def calculateDistance(row: pd.Series) -> float:
    R = 6373.0
    pickup_lat = radians(row['pickup_latitude'])
    pickup_lon = radians(row['pickup_longitude'])
    dropoff_lat = radians(row['dropoff_latitude'])
    dropoff_lon = radians(row['dropoff_longitude'])
    dlon = dropoff_lon - pickup_lon
    dlat = dropoff_lat - pickup_lat
    a = sin(dlat / 2)**2 + cos(pickup_lat) * cos(dropoff_lat) * sin(dlon / 2)**2
    c = 2 * atan2(sqrt(a), sqrt(1 - a))
    return R * c


def calculateBearing(lat1: Any, lng1: Any, lat2: Any, lng2: Any) -> Any:
    lng_delta_rad = np.radians(lng2 - lng1)
    lat1, lng1, lat2, lng2 = map(np.radians, (lat1, lng1, lat2, lng2))
    y = np.sin(lng_delta_rad) * np.cos(lat2)
    x = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(lng_delta_rad)
    return np.degrees(np.arctan2(y, x))


def encodeDays(day_of_week: str) -> int:
    day_dict = {'Sunday': 0, 'Monday': 1, 'Tuesday': 2, 'Wednesday': 3, 'Thursday': 4,
                'Friday': 5, 'Saturday': 6}
    return day_dict[day_of_week]


def _author_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Cells 3, 11, 13, 16, 63 (and 85 for test)."""
    df = df.copy()
    df['pickup_datetime'] = pd.to_datetime(df['pickup_datetime'], format='%Y-%m-%d %H:%M:%S')
    df['pickup_date'] = df['pickup_datetime'].dt.date
    df['pickup_day'] = df['pickup_datetime'].apply(lambda x: x.day)
    df['pickup_hour'] = df['pickup_datetime'].apply(lambda x: x.hour)
    df['pickup_day_of_week'] = df['pickup_datetime'].apply(lambda x: calendar.day_name[x.weekday()])
    df['pickup_latitude_round3'] = df['pickup_latitude'].apply(lambda x: round(x, 3))
    df['pickup_longitude_round3'] = df['pickup_longitude'].apply(lambda x: round(x, 3))
    df['dropoff_latitude_round3'] = df['dropoff_latitude'].apply(lambda x: round(x, 3))
    df['dropoff_longitude_round3'] = df['dropoff_longitude'].apply(lambda x: round(x, 3))
    df['trip_distance'] = df.apply(lambda row: calculateDistance(row), axis=1)
    df['bearing'] = df.apply(lambda row: calculateBearing(
        row['pickup_latitude_round3'], row['pickup_longitude_round3'],
        row['dropoff_latitude_round3'], row['dropoff_longitude_round3']), axis=1)
    return df


def _through_csv(df: pd.DataFrame) -> pd.DataFrame:
    """Cells 95 and 97: written to CSV and read back."""
    buffer = io.StringIO()
    df.to_csv(buffer, index=False)
    buffer.seek(0)
    return pd.read_csv(buffer)


def log_through_csv(y: np.ndarray) -> np.ndarray:
    """Cells 90, 95, 97: log(trip_duration) is read back from the author's CSV."""
    logged = np.log(y)
    return _through_csv(pd.DataFrame(logged)).to_numpy().reshape(logged.shape)


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 3–97: train rows are the first `first_part`, test rows the rest."""

    def __init__(self, first_part: int = 0, kmeans_seed: int = 0) -> None:
        self.first_part = first_part
        self.kmeans_seed = kmeans_seed

    def _parts(self, X: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        cut = self.first_part or len(X)
        return X.iloc[:cut], X.iloc[cut:]

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        train, test = self._parts(X)
        coords = np.vstack((train[['pickup_latitude', 'pickup_longitude']].values,
                            train[['dropoff_latitude', 'dropoff_longitude']].values,
                            test[['pickup_latitude', 'pickup_longitude']].values,
                            test[['dropoff_latitude', 'dropoff_longitude']].values))
        self.kmeans_ = KMeans(n_clusters=8, random_state=self.kmeans_seed).fit(coords)
        self.encoders_ = {}
        for col in train.columns:
            if train[col].dtype == object or pd.api.types.is_string_dtype(train[col]):
                if len(list(train[col].unique())) <= 2:
                    self.encoders_[col] = preprocessing.LabelEncoder().fit(train[col].astype(object))
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = _author_columns(X)
        df.loc[:, 'pickup_neighbourhood'] = self.kmeans_.predict(df[['pickup_latitude', 'pickup_longitude']].values)
        df.loc[:, 'dropoff_neighbourhood'] = self.kmeans_.predict(df[['dropoff_latitude', 'dropoff_longitude']].values)
        df['pickup_day_of_week'] = df['pickup_day_of_week'].apply(lambda x: encodeDays(x))
        df = _through_csv(df)
        for col, le in self.encoders_.items():
            df[col] = le.transform(df[col].astype(object))
        return df[FEATURES]


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    forest = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=N_JOBS)
    return Pipeline([
        ("features", AuthorFeatures()),
        ("model", TransformedTargetRegressor(regressor=forest, func=log_through_csv, inverse_func=np.exp,
                                             check_inverse=False)),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    if "features" in pipeline.named_steps:
        pipeline.set_params(features__first_part=len(train))
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    fit_rows, held_rows = features.iloc[:len(train)], features.iloc[len(train):]
    X_fit, _, y_fit, _ = train_test_split(
        fit_rows, train[TARGET].to_numpy(), test_size=0.25, random_state=AUTHOR_SPLIT_SEED
    )
    model.fit(X_fit, y_fit)
    predicted = model.predict(held_rows)
    metric = np.sqrt(mean_squared_log_error(held[TARGET].to_numpy(), np.clip(predicted, 0, None)))
    return RunResult(float(metric), held.index.to_numpy(), predicted)
