"""CES adapter: Kaggle kernel eraaz1/taxi-fare-with-linear-regression (E70, 03.11.2026).

new-york-city-taxi-fare-prediction: the fare of a New York taxi ride. The notebook's
linear regression re-expressed as a scikit-learn Pipeline; the notebook is not executed.
Cell numbers are those of taxi-fare-with-linear-regression.ipynb.

  types    — the author's read types (cell 4): fare and coordinates float32, passenger
             count uint8, key dropped; pickup_datetime parsed (cell 6).
  rows     — the author's cleaning of the training part only (cells 12, 23, 25, 29, 33):
             rows with a gap dropped, fares below 0 and outside [2.5, 100], latitudes
             outside [40, 42] and longitudes outside [-75, -72] at pickup or dropoff,
             passenger counts 208, 129, 9 and 7. Filters on the training part's target
             (02.11/c); the holdout is not filtered, as the author's test was not.
  features — cells 38–50, written as the author wrote them, over float32 columns:
             great-circle (haversine) distance, cartesian x/y of both ends on a sphere,
             euclidean and manhattan distance between them, absolute longitude and
             latitude differences, pickup hour, day of month, day of week, month and
             year; pickup_datetime dropped; the downcasting of cell 50 (in pandas 3 a
             `.loc[:, cols] =` assignment keeps the column type and stores the cast
             values, as the original does in the same environment). Row by row, nothing
             fitted, so train and test going through it apart equals the author's
             concatenation (cell 36) and split (cell 51).
  fill     — gaps in the features filled with 0. Not the author's: one holdout row has
             no dropoff coordinates, which LinearRegression refuses (02.11/e); the same
             patch goes into the original (patches.md). Training rows have no gaps after
             the cleaning, so it changes nothing there.
  model    — LinearRegression with default settings on all remaining columns (cells
             80–81).

Not transferred: EDA, descriptive statistics, plots, datashader and folium maps (cells
5–10, 15–17, 21, 27, 31, 47, 53–77) and the submission file (cell 82). The author's split
of the concatenated frame at the hard-coded row 4892576 (cell 51, the size of the
author's cleaned 5-million-row train) is the training part's length here and in the
original. No random step: the model is deterministic.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
RMSE as the competition scores it; predictions are the fares.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "eraaz1/taxi-fare-with-linear-regression"
COMPETITION = "new-york-city-taxi-fare-prediction"
TASK = "regression"
TARGET = "fare_amount"
METRIC = "rmse"
MSS_COLUMNS = ("pickup_datetime", "dropoff_longitude", "dropoff_latitude")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

FLOAT32 = ["fare_amount", "pickup_longitude", "pickup_latitude", "dropoff_longitude", "dropoff_latitude"]


def _author_types(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop(columns=["key"], errors="ignore")
    types = {c: "float32" for c in FLOAT32 if c in df.columns}
    types["passenger_count"] = "uint8"
    return df.astype(types)


def _training_rows(train: pd.DataFrame) -> pd.DataFrame:
    """Cells 12, 23, 25, 29, 33 on the training part, typed as the author read it."""
    train = _author_types(train)
    train = train.dropna(how="any", axis=0)
    train = train.loc[~(train.fare_amount < 0)]
    train = train.loc[~((train.fare_amount > 100) | (train.fare_amount < 2.5))]
    train = train.loc[train.pickup_latitude.between(left=40, right=42), :]
    train = train.loc[train.dropoff_latitude.between(left=40, right=42), :]
    train = train.loc[train.pickup_longitude.between(left=-75, right=-72), :]
    train = train.loc[train.dropoff_longitude.between(left=-75, right=-72), :]
    drop = (train.passenger_count == 208) | (train.passenger_count == 129) | (train.passenger_count == 9) | (train.passenger_count == 7)
    return train.loc[~drop]


def great_circle_distance(lon1: Any, lat1: Any, lon2: Any, lat2: Any) -> Any:
    R = 6371000
    lon1, lat1, lon2, lat2 = map(np.radians, [lon1, lat1, lon2, lat2])
    dis_lon = lon2 - lon1
    dis_lat = lat2 - lat1
    a = np.sin(dis_lat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dis_lon / 2) ** 2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    dis_m = R * c
    dis_km = dis_m / 1000
    return dis_km


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 4, 6 and 38–50, row by row."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        merged = _author_types(X).copy()
        merged['pickup_datetime'] = pd.to_datetime(merged['pickup_datetime'])
        merged['great_circle_distance'] = great_circle_distance(merged.pickup_longitude, merged.pickup_latitude, merged.dropoff_longitude, merged.dropoff_latitude)
        R = 6371000
        lon1, lat1, lon2, lat2 = map(np.radians, [merged.pickup_longitude, merged.pickup_latitude, merged.dropoff_longitude, merged.dropoff_latitude])
        merged['pickup_x'] = R * np.cos(lon1) * np.cos(lat1)
        merged['pickup_y'] = R * np.sin(lon1) * np.cos(lat1)
        merged['dropoff_x'] = R * np.cos(lon2) * np.cos(lat2)
        merged['dropoff_y'] = R * np.sin(lon2) * np.cos(lat2)
        x1 = merged['pickup_x']
        y1 = merged['pickup_y']
        x2 = merged['dropoff_x']
        y2 = merged['dropoff_y']
        merged['euclidean_distance'] = (np.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)) / 1000
        merged['manhattan_distance'] = (np.abs(x1 - x2) + np.abs(y1 - y2)) / 1000
        merged['abs_lon_diff'] = np.abs(merged.pickup_longitude - merged.dropoff_longitude)
        merged['abs_lat_diff'] = np.abs(merged.pickup_latitude - merged.dropoff_latitude)
        merged['pickup_hour'] = merged.pickup_datetime.dt.hour
        merged['pickup_date'] = merged.pickup_datetime.dt.day
        merged['pickup_day_of_week'] = merged.pickup_datetime.dt.dayofweek
        merged['pickup_month'] = merged.pickup_datetime.dt.month
        merged['pickup_year'] = merged.pickup_datetime.dt.year
        merged = merged.drop(['pickup_datetime'], axis=1)
        merged.loc[:, ['pickup_hour', 'pickup_date', 'pickup_day_of_week', 'pickup_month']] = merged.loc[:, ['pickup_hour', 'pickup_date', 'pickup_day_of_week', 'pickup_month']].astype(np.uint8)
        merged.loc[:, ['great_circle_distance', 'euclidean_distance', 'manhattan_distance']] = merged.loc[:, ['great_circle_distance', 'euclidean_distance', 'manhattan_distance']].astype(np.float32)
        merged.loc[:, ['pickup_year']] = merged.loc[:, ['pickup_year']].astype('int16')
        return merged


class FillGaps(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: Any = None) -> "FillGaps":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.fillna(0)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("features", AuthorFeatures()),
        ("fill", FillGaps()),
        ("model", LinearRegression()),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    train = _training_rows(frame.loc[~test])
    pipeline.fit(train.drop(columns=[TARGET]), train[TARGET])
    held = frame.loc[test]
    predictions = pipeline.predict(held.drop(columns=[TARGET]))
    metric = np.sqrt(mean_squared_error(held[TARGET], predictions))
    return RunResult(float(metric), held.index.to_numpy(), predictions)
