"""CES adapter: Kaggle kernel yekahaaagayeham/new-york-city-taxi-fare-prediction-eda-baseline (E70).

new-york-city-taxi-fare-prediction: the fare of a taxi ride in New York, scored by RMSE.
The notebook's last submission re-expressed as a scikit-learn Pipeline; the notebook is
not executed. Cell numbers are those of new-york-city-taxi-fare-prediction-eda-baseline.ipynb.

  read     — the author's read of train.csv (cells 22, 23, 25): every data row is kept
             when random.random() <= 0.2, drawn from Python's random seeded with 7 row by
             row (skiprows=skip_row), key dropped, fare_amount as float16, pickup and
             dropoff longitude and pickup latitude as float32, dropoff latitude left
             float64 (the author's dtype dict omits it), passenger_count as uint8,
             pickup_datetime parsed. The holdout is read as the author reads test.csv
             (cell 17): default dtypes, pickup_datetime parsed. Done in `run`, before the
             pipeline, as the author's read_csv is.
  features — haversine trip distance (cells 37–39, 100), year, month, day, weekday and
             hour of the pickup (cells 41–42, 100), haversine distance of the dropoff from
             JFK, LGA, EWR, the Met and the WTC (cells 44–46, 100); row by row, the same
             code on the training rows and the holdout.
  model    — training rows kept when fare_amount is in [1, 500], both longitudes in
             [-75, -72], both latitudes in [40, 42] and passenger_count in [1, 6]
             (cells 48–49); 80 % of them by train_test_split(test_size=0.2,
             random_state=42) (cell 88); XGBRegressor(objective reg:squarederror,
             500 trees, max_depth 5, learning_rate 0.1, subsample 0.8,
             colsample_bytree 0.8, random_state 42) on the 16 columns of cell 92
             (cells 143–144); predictions on the holdout (cell 146,
             xgb_tuned_submission.csv).

Not transferred: EDA, histograms and scatter plots (cells 26–34, 53–85); the linear
regression, ridge, random forest and default XGBoost models and their submissions
(cells 105–132) and the tuning curves (cells 134–142), whose best values the final model
does not read: the last submission is the tuned XGBoost (21.10/1); the validation
scores of cell 145.

Kept as the author has it: the training rows are float32/uint8 and the holdout float64/
int64, so distances are computed at different precisions on the two parts; one holdout
row has no dropoff coordinates and XGBoost takes it as missing (the E71 original guards
the linear models' submissions instead, 02.11 e). The 20 % row sample is drawn with the
author's seed 7 and the validation split with the author's seed 42 whatever the run's
seed; the run's seed goes to the booster only.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), RMSE of
the predictions in dollars.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "yekahaaagayeham/new-york-city-taxi-fare-prediction-eda-baseline"
COMPETITION = "new-york-city-taxi-fare-prediction"
TASK = "regression"
TARGET = "fare_amount"
METRIC = "rmse"
MSS_COLUMNS = ("pickup_datetime", "dropoff_longitude", "dropoff_latitude")  # 20.10/4
# The booster's settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "n_estimators")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

SAMPLE_FRAC = 0.20
SAMPLE_SEED = 7
SELECTED_COLS = ['fare_amount', 'pickup_datetime', 'pickup_longitude', 'pickup_latitude',
                 'dropoff_longitude', 'dropoff_latitude', 'passenger_count']
DTYPES = {
    'fare_amount': 'float16',
    'pickup_longitude': 'float32',
    'pickup_latitude': 'float32',
    'dropoff_longitude': 'float32',
    'passenger_count': 'uint8'
}
LANDMARKS = [('jfk', (-73.7781, 40.6413)), ('lga', (-73.8740, 40.7769)),
             ('ewr', (-74.1745, 40.6895)), ('met', (-73.9632, 40.7794)),
             ('wtc', (-74.0099, 40.7126))]
INPUT_COLS = ['pickup_longitude', 'pickup_latitude',
              'dropoff_longitude', 'dropoff_latitude', 'passenger_count',
              'trip_distance', 'year', 'month', 'day', 'weekday',
              'pickup_datetime_hour', 'jfk_drop_distance', 'lga_drop_distance',
              'ewr_drop_distance', 'met_drop_distance', 'wtc_drop_distance']
VALID_SEED = 42


def haversine_np(lon1: Any, lat1: Any, lon2: Any, lat2: Any) -> Any:
    lon1, lat1, lon2, lat2 = map(np.radians, [lon1, lat1, lon2, lat2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = np.sin(dlat/2.0)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2.0)**2
    c = 2 * np.arcsin(np.sqrt(a))
    return 6367 * c


def read_train(part: pd.DataFrame) -> pd.DataFrame:
    """Cell 25: the rows read_csv keeps under skip_row, in the author's dtypes."""
    rng = random.Random(SAMPLE_SEED)
    keep = np.array([not rng.random() > SAMPLE_FRAC for _ in range(len(part))], dtype=bool)
    df = part.loc[keep, SELECTED_COLS].astype(DTYPES)
    df['pickup_datetime'] = pd.to_datetime(df['pickup_datetime'])
    return df


def read_test(part: pd.DataFrame) -> pd.DataFrame:
    """Cell 17: test.csv with default dtypes and pickup_datetime parsed."""
    df = part.copy()
    df['pickup_datetime'] = pd.to_datetime(df['pickup_datetime'])
    return df


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 37–46 and 100: distance, date parts and landmark distances, row by row."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        df['trip_distance'] = haversine_np(df['pickup_longitude'], df['pickup_latitude'],
                                           df['dropoff_longitude'], df['dropoff_latitude'])
        col = 'pickup_datetime'
        df['year'] = df[col].dt.year
        df['month'] = df[col].dt.month
        df['day'] = df[col].dt.day
        df['weekday'] = df[col].dt.weekday
        df[col + '_hour'] = df[col].dt.hour
        for name, (lon, lat) in LANDMARKS:
            df[name + '_drop_distance'] = haversine_np(lon, lat, df['dropoff_longitude'],
                                                       df['dropoff_latitude'])
        return df


def remove_outliers_mask(df: pd.DataFrame, fare: pd.Series) -> pd.Series:
    """Cell 48 as a mask; the fare is the training target."""
    return ((fare >= 1.) &
            (fare <= 500.) &
            (df['pickup_longitude'] >= -75) &
            (df['pickup_longitude'] <= -72) &
            (df['dropoff_longitude'] >= -75) &
            (df['dropoff_longitude'] <= -72) &
            (df['pickup_latitude'] >= 40) &
            (df['pickup_latitude'] <= 42) &
            (df['dropoff_latitude'] >= 40) &
            (df['dropoff_latitude'] <= 42) &
            (df['passenger_count'] >= 1) &
            (df['passenger_count'] <= 6))


class FilteredXGB(RegressorMixin, BaseEstimator):
    """Cells 48–49, 88, 92 and 143–144: outlier filter, the author's 80 % split, XGBoost."""

    def __init__(self, n_estimators: int = 500, max_depth: int = 5, learning_rate: float = 0.1,
                 subsample: float = 0.8, colsample_bytree: float = 0.8,
                 valid_seed: int = VALID_SEED, random_state: int = 42) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.valid_seed = valid_seed
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "FilteredXGB":
        keep = remove_outliers_mask(X, y)
        X, y = X[keep], y[keep]
        train_inputs, _, train_targets, _ = train_test_split(
            X[INPUT_COLS], y, test_size=0.2, random_state=self.valid_seed
        )
        self.model_ = XGBRegressor(objective='reg:squarederror', n_jobs=N_JOBS,
                                   random_state=self.random_state,
                                   n_estimators=self.n_estimators, max_depth=self.max_depth,
                                   learning_rate=self.learning_rate, subsample=self.subsample,
                                   colsample_bytree=self.colsample_bytree)
        self.model_.fit(train_inputs, train_targets)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(X[INPUT_COLS])


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", FilteredXGB())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    train = read_train(frame.loc[~test])
    held = read_test(frame.loc[test].drop(columns=[TARGET]))
    pipeline.fit(train.drop(columns=[TARGET]), train[TARGET])
    predictions = pipeline.predict(held)
    metric = float(np.sqrt(mean_squared_error(frame.loc[test, TARGET], predictions)))
    return RunResult(metric, frame.index[test].to_numpy(), predictions)
