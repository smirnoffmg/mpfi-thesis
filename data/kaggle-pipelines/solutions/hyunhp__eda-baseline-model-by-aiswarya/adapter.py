"""CES adapter: Kaggle kernel hyunhp/eda-baseline-model-by-aiswarya (E70, 05.11.2026).

nyc-taxi-trip-duration: the duration of a taxi trip in seconds, scored by RMSLE. The
notebook's last submission (the random forest of cells 94–97) re-expressed as a
scikit-learn Pipeline; the notebook is not executed. Cell numbers are those of
eda-baseline-model-by-aiswarya.ipynb. The author's cell 0 says the kernel is copied from
aiswaryaramachandran/eda-baseline-model-0-40-rmse.

  features — the author's feature code, kept as written, training rows and holdout rows
             each by their own cells, as the author does train and test apart:
             training part (cells 4, 12, 14, 16–17, 55–56, 66): pickup day, hour and
             day-of-week name from pickup_datetime (strict format '%Y-%m-%d %H:%M:%S'),
             coordinates rounded to 3 places with Python round — dropoff_longitude_round3
             is taken from pickup_longitude (cell 14, kept), haversine distance with
             R = 6373 on the raw coordinates, bearing on the rounded ones, and the
             neighbourhoods of a KMeans(8, random_state 0) predicted on
             [pickup_latitude, dropoff_longitude] and [dropoff_latitude, pickup_longitude]
             (cell 66, kept); holdout (cell 76): the same steps with the dropoff longitude
             rounded from its own column and the neighbourhoods on [pickup_latitude,
             pickup_longitude] and [dropoff_latitude, dropoff_longitude]. The KMeans is
             fitted on the pickup and dropoff coordinates of the training part and the
             holdout together (cell 66), so the transformer sees every row at once: the
             training part first, the holdout after (`first_part` rows).
             Then the day name coded Sunday 0 … Saturday 6 (cells 81–82), the round trip
             through input_training.csv / input_testing.csv (cell 83, here an in-memory
             CSV: values are parsed back as the author's read_csv parses them), the
             LabelEncoder of text columns with at most two levels fitted on the training
             part (store_and_fwd_flag; cells 84–85), and id, pickup_date and
             pickup_datetime dropped (cell 85): 14 columns in the author's order.
  model    — RandomForestRegressor(n_estimators 10, random_state = the run's seed; the
             author typed 42) on log(trip_duration), fitted on the 75 % of the training
             part left by train_test_split(test_size 0.25, random_state 42) (cells 86–87,
             94–95; no imputation, imputation=False); the prediction is exp of the
             forest's (cell 97).

Not transferred: the EDA, maps and plots (cells 6–74 except the feature cells above; the
average speed and hour-scale duration of cells 18 and 71 and every dropoff_datetime
feature of cell 12 are dropped by the author in cell 78 before any model), the linear
regression and its submission (cells 89–92, an earlier submission: 21.10/1 takes the last
one), the validation RMSE prints (cells 91, 96) and the submission file.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
KMeans has n_init='auto' (one k-means++ start) where the author's scikit-learn made ten.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), RMSLE of the
predicted seconds; predictions are the seconds.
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
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_log_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "hyunhp/eda-baseline-model-by-aiswarya"
COMPETITION = "nyc-taxi-trip-duration"
TASK = "regression"
TARGET = "trip_duration"
METRIC = "rmsle"
MSS_COLUMNS = ("pickup_longitude", "dropoff_latitude", "pickup_latitude")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
DAYS = {'Sunday': 0, 'Monday': 1, 'Tuesday': 2, 'Wednesday': 3, 'Thursday': 4,
        'Friday': 5, 'Saturday': 6}
OUT_COLUMNS = ['id', 'vendor_id', 'pickup_datetime', 'passenger_count', 'store_and_fwd_flag',
               'pickup_date', 'pickup_day', 'pickup_hour', 'pickup_day_of_week',
               'pickup_latitude_round3', 'pickup_longitude_round3', 'dropoff_latitude_round3',
               'dropoff_longitude_round3', 'trip_distance', 'bearing', 'pickup_neighbourhood',
               'dropoff_neighbourhood']


def _distance(pickup_lat: float, pickup_lon: float, dropoff_lat: float, dropoff_lon: float) -> float:
    R = 6373.0
    pickup_lat, pickup_lon = radians(pickup_lat), radians(pickup_lon)
    dropoff_lat, dropoff_lon = radians(dropoff_lat), radians(dropoff_lon)
    dlon = dropoff_lon - pickup_lon
    dlat = dropoff_lat - pickup_lat
    a = sin(dlat / 2) ** 2 + cos(pickup_lat) * cos(dropoff_lat) * sin(dlon / 2) ** 2
    c = 2 * atan2(sqrt(a), sqrt(1 - a))
    return R * c


def _bearing(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    lng_delta_rad = np.radians(lng2 - lng1)
    lat1, lng1, lat2, lng2 = map(np.radians, (lat1, lng1, lat2, lng2))
    y = np.sin(lng_delta_rad) * np.cos(lat2)
    x = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(lng_delta_rad)
    return np.degrees(np.arctan2(y, x))


def _round3(s: pd.Series) -> pd.Series:
    return s.apply(lambda x: round(x, 3))


def _features(df: pd.DataFrame, kmeans: KMeans, training: bool) -> pd.DataFrame:
    df = df.copy()
    df['pickup_datetime'] = pd.to_datetime(df['pickup_datetime'], format='%Y-%m-%d %H:%M:%S')
    df['pickup_date'] = df['pickup_datetime'].dt.date
    df['pickup_day'] = df['pickup_datetime'].apply(lambda x: x.day)
    df['pickup_hour'] = df['pickup_datetime'].apply(lambda x: x.hour)
    df['pickup_day_of_week'] = df['pickup_datetime'].apply(lambda x: calendar.day_name[x.weekday()])
    df['pickup_latitude_round3'] = _round3(df['pickup_latitude'])
    df['pickup_longitude_round3'] = _round3(df['pickup_longitude'])
    df['dropoff_latitude_round3'] = _round3(df['dropoff_latitude'])
    # Cell 14 rounds the training part's dropoff longitude from the pickup longitude; cell 76
    # does the holdout from its own column.
    df['dropoff_longitude_round3'] = _round3(df['pickup_longitude' if training else 'dropoff_longitude'])
    df['trip_distance'] = [
        _distance(*row) for row in zip(df['pickup_latitude'], df['pickup_longitude'],
                                       df['dropoff_latitude'], df['dropoff_longitude'])
    ]
    df['bearing'] = [
        _bearing(*row) for row in zip(df['pickup_latitude_round3'], df['pickup_longitude_round3'],
                                      df['dropoff_latitude_round3'], df['dropoff_longitude_round3'])
    ]
    # Cell 66 predicts the training part's neighbourhoods on crossed coordinates; cell 76
    # the holdout's on its own pairs.
    pickup = ['pickup_latitude', 'dropoff_longitude'] if training else ['pickup_latitude', 'pickup_longitude']
    dropoff = ['dropoff_latitude', 'pickup_longitude'] if training else ['dropoff_latitude', 'dropoff_longitude']
    df['pickup_neighbourhood'] = kmeans.predict(df[pickup].to_numpy())
    df['dropoff_neighbourhood'] = kmeans.predict(df[dropoff].to_numpy())
    df['pickup_day_of_week'] = df['pickup_day_of_week'].apply(lambda x: DAYS[x])
    return df[OUT_COLUMNS]


def _through_csv(df: pd.DataFrame) -> pd.DataFrame:
    buffer = io.StringIO()
    df.to_csv(buffer, index=False)
    buffer.seek(0)
    return pd.read_csv(buffer)


def _text(s: pd.Series) -> bool:
    return s.dtype == object or pd.api.types.is_string_dtype(s)


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 4–85 over every row: the training part's cells on the first `first_part` rows."""

    def __init__(self, first_part: int = 0, kmeans_seed: int = 0) -> None:
        self.first_part = first_part
        self.kmeans_seed = kmeans_seed

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        cut = self.first_part or len(X)
        train, test = X.iloc[:cut], X.iloc[cut:]
        coords = np.vstack((train[['pickup_latitude', 'pickup_longitude']].values,
                            train[['dropoff_latitude', 'dropoff_longitude']].values,
                            test[['pickup_latitude', 'pickup_longitude']].values,
                            test[['dropoff_latitude', 'dropoff_longitude']].values))
        with threadpool_limits(N_JOBS):
            kmeans = KMeans(n_clusters=8, random_state=self.kmeans_seed).fit(coords)
            training = _through_csv(_features(train, kmeans, training=True))
            testing = _through_csv(_features(test, kmeans, training=False)) if len(test) else None
        for col in training.columns:
            if _text(training[col]) and len(list(training[col].unique())) <= 2:
                le = preprocessing.LabelEncoder().fit(training[col])
                training[col] = le.transform(training[col])
                if testing is not None:
                    testing[col] = le.transform(testing[col])
        drop = ['pickup_date', 'pickup_datetime', 'id']
        parts = [training.drop(columns=drop)]
        if testing is not None:
            parts.append(testing.drop(columns=drop))
        return np.vstack([np.array(p) for p in parts])


class AuthorForest(RegressorMixin, BaseEstimator):
    """Cells 79, 86–87, 94–97: a forest on log seconds, fitted on 75 % of what it is given."""

    def __init__(self, n_estimators: int = 10, random_state: int = 42, valid_seed: int = 42,
                 split: float = 0.25) -> None:
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.valid_seed = valid_seed
        self.split = split

    def fit(self, X: np.ndarray, y: Any) -> "AuthorForest":
        # The log target goes through input_training.csv with the features (cells 79, 83).
        labels = np.array(_through_csv(pd.DataFrame(
            {'log_trip_duration': pd.Series(np.asarray(y)).apply(lambda x: np.log(x))}
        ))['log_trip_duration'])
        train_features, _, train_labels, _ = train_test_split(
            X, labels, test_size=self.split, random_state=self.valid_seed
        )
        self.forest_ = RandomForestRegressor(n_estimators=self.n_estimators,
                                             random_state=self.random_state, n_jobs=N_JOBS)
        self.forest_.fit(train_features, train_labels)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.exp(self.forest_.predict(X))


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", AuthorForest())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    if "features" in pipeline.named_steps:
        pipeline.set_params(features__first_part=len(train))
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    model.fit(features[:len(train)], train[TARGET].to_numpy())
    predicted = model.predict(features[len(train):])
    metric = np.sqrt(mean_squared_log_error(held[TARGET].to_numpy(), np.clip(predicted, 0, None)))
    return RunResult(float(metric), held.index.to_numpy(), predicted)
