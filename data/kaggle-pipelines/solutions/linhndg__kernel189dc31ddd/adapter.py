"""CES adapter: Kaggle kernel linhndg/kernel189dc31ddd (E70, 04.11.2026).

new-york-city-taxi-fare-prediction: the fare of a taxi ride. The notebook's LightGBM
model re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell
numbers are those of kernel189dc31ddd.ipynb.

  features — fit_transform is the author's training path, transform the test path:
             the training rows take the dtypes of cell 2 (float32 coordinates and fare,
             uint8 passenger_count), the test rows keep pandas defaults (cell 13 reads
             test.csv without dtypes). Then pickup_datetime parsed with the author's
             format (cells 15, 17), hour/day/month/year/day_of_week (cells 19–20),
             absolute coordinate differences in miles (×50, ×69; cells 26–27) and the
             Manhattan distance rotated by 0.506 rad (cell 28); key and pickup_datetime
             dropped (cells 36, 44).
  model    — training rows with fare_amount >= 0 (cell 9), without gaps in the
             author's columns (cell 12; distance is computed after it, so a zero-length
             ride keeps its NaN distance), and with all four coordinates inside the
             test set's min–max (cell 23: `test_bounds`, set by `run` from the holdout
             rows, as the author takes them from test.csv); a 10 % split with the
             author's random_state 123 (cell 39) for early stopping; lgbm.train with the
             params of cell 41 (gbdt, 31 leaves, lr 0.1, max_bin 10000, bagging_fraction
             1 with subsample 0.8 and bagging_freq 10, zero_as_missing, num_rounds 50000
             over num_boost_round 10000), year/month/day/day_of_week categorical, early
             stopping after 1000 rounds on RMSE (cell 42); prediction at best_iteration
             (cell 45). The model seed goes to LightGBM's `seed`; the author sets none.

Not carried over: the direction feature (cells 31–32) — the author assigns it to
`train_df`, the raw frame of cell 2 that is never used again, and to the test frame; the
model is trained without it, and the extra last test column is ignored at prediction
(LightGBM 4 needs predict_disable_shape_check for that; the original gets the same
compatibility patch). Radians of the coordinates (cell 34): computed and discarded.
The feather round trip (cells 3–4), EDA and plots (cells 1, 5–8, 10–11, 14, 16, 21, 24,
29, 35, 37, 43) and the submission file (cell 46).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), RMSE as
the competition scores it; predictions are the fares.

Data: the competition's training frame as check-data built it (E65), 100 000 rows,
cached as <data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import lightgbm as lgbm
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "linhndg/kernel189dc31ddd"
COMPETITION = "new-york-city-taxi-fare-prediction"
TASK = "regression"
TARGET = "fare_amount"
METRIC = "rmse"
MSS_COLUMNS = ("pickup_datetime", "dropoff_longitude", "dropoff_latitude")  # 20.10/4
MODEL_PARAMS = ("num_leaves", "max_bin")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
TRAIN_TYPES = {'pickup_longitude': 'float32', 'pickup_latitude': 'float32',
               'dropoff_longitude': 'float32', 'dropoff_latitude': 'float32',
               'passenger_count': 'uint8'}
COORDS = ('pickup_longitude', 'pickup_latitude', 'dropoff_longitude', 'dropoff_latitude')
CATEGORICAL = ['year', 'month', 'day', 'day_of_week']
MEAS_ANG = 0.506
PARAMS = {
    'boosting_type': 'gbdt', 'objective': 'regression', 'learning_rate': 0.1,
    'max_depth': -1, 'subsample': 0.8, 'bagging_fraction': 1, 'bagging_freq': 10,
    'metric': 'rmse', 'zero_as_missing': True, 'num_rounds': 50000,
}


def _features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['pickup_datetime'] = pd.to_datetime(df['pickup_datetime'], format="%Y-%m-%d %H:%M:%S UTC")
    df['hour'] = df.pickup_datetime.dt.hour
    df['day'] = df.pickup_datetime.dt.day
    df['month'] = df.pickup_datetime.dt.month
    df['year'] = df.pickup_datetime.dt.year
    df['day_of_week'] = df.pickup_datetime.dt.dayofweek
    abs_diff_longitude = (df.dropoff_longitude - df.pickup_longitude).abs() * 50
    abs_diff_latitude = (df.dropoff_latitude - df.pickup_latitude).abs() * 69
    euclidean = (abs_diff_latitude**2 + abs_diff_longitude**2)**0.5
    angle = np.arctan(abs_diff_longitude / abs_diff_latitude) - MEAS_ANG
    df['distance'] = (euclidean * np.sin(angle)).abs() + (euclidean * np.cos(angle)).abs()
    return df.drop(columns=['key', 'pickup_datetime'], errors='ignore')


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 2, 13–28, 36, 44: the training path casts to the author's dtypes, the test path does not."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def fit_transform(self, X: pd.DataFrame, y: Any = None, **fit_params: Any) -> pd.DataFrame:
        return _features(X.astype(TRAIN_TYPES))

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return _features(X)


class AuthorLightGBM(RegressorMixin, BaseEstimator):
    """Cells 9, 12, 23, 39–45: the author's row filters, split and lgbm.train."""

    def __init__(self, test_bounds: dict[str, tuple[float, float]] | None = None,
                 valid_seed: int = 123, random_state: int = 0, num_leaves: int = 31,
                 max_bin: int = 10000) -> None:
        self.test_bounds = test_bounds
        self.valid_seed = valid_seed
        self.random_state = random_state
        self.num_leaves = num_leaves
        self.max_bin = max_bin

    def fit(self, X: pd.DataFrame, y: Any) -> "AuthorLightGBM":
        y = pd.Series(np.asarray(y), index=X.index).astype('float32')
        keep = (y >= 0) & X.drop(columns=['distance']).notna().all(axis=1)
        X, y = X[keep], y[keep]
        for column, (low, high) in (self.test_bounds or {}).items():
            inside = X[column].between(low, high)
            X, y = X[inside], y[inside]
        x_fit, x_valid, y_fit, y_valid = train_test_split(
            X, y, random_state=self.valid_seed, test_size=0.1)
        params = {**PARAMS, 'num_leaves': self.num_leaves, 'max_bin': self.max_bin,
                  'nthread': N_JOBS, 'seed': self.random_state, 'verbose': -1}
        train_set = lgbm.Dataset(x_fit, y_fit, categorical_feature=CATEGORICAL)
        valid_set = lgbm.Dataset(x_valid, y_valid, categorical_feature=CATEGORICAL)
        self.booster_ = lgbm.train(params, train_set=train_set, num_boost_round=10000,
                                   valid_sets=valid_set,
                                   callbacks=[lgbm.early_stopping(1000, verbose=False)])
        self.n_train_ = len(X)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.booster_.predict(X, num_iteration=self.booster_.best_iteration)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", AuthorLightGBM())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    held = features.loc[test]
    bounds = {c: (held[c].min(), held[c].max()) for c in COORDS if c in held.columns}
    pipeline.set_params(model__test_bounds=bounds)
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    predictions = pipeline.predict(held)
    metric = np.sqrt(mean_squared_error(frame.loc[test, TARGET], predictions))
    return RunResult(float(metric), frame.index[test].to_numpy(), predictions)
