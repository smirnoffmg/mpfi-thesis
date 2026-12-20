"""CES adapter: Kaggle kernel rinnqd/workshop-new-york-taxi-supcom (E70, transfer of 05.11.2026).

new-york-city-taxi-fare-prediction: the fare of a New York taxi ride. The notebook's
LightGBM regressor re-expressed as a scikit-learn Pipeline; the notebook is not executed.
Cell numbers are those of workshop-new-york-taxi-supcom.ipynb.

  filter   — training rows only (cell 3): fare in (0, 200), passenger_count in [0, 8],
             pickup and dropoff inside longitude [-74.5, -72.8] and latitude [40.5, 41.8],
             then rows with a gap in any column dropped (`train_filter`, applied in `run`
             to the training part; the holdout, like the author's test, is not filtered).
  features — the author's row-wise features (cells 6–16), in the column order of the
             second `features` list of cell 27: haversine distance in miles between
             pickup and dropoff on the raw coordinates (cells 6–8), absolute latitude and
             longitude differences (cells 9–10), distances of pickup and dropoff to four
             points — New York centre, JFK, EWR, LGA (cells 11–12) —, the coordinates
             shifted by the box corner (-74.5, 40.5) and made absolute (cell 14), their
             cos, sin and square (cell 15) and the pickup and dropoff products (cell 16).
  model    — LGBMRegressor with the author's `params` (cell 28: gbdt, regression, rmse,
             lr 0.1, 256 leaves, depth 10, min_child_samples 200, subsample 0.7 every
             iteration, colsample_bytree 0.7, min_child_weight 0, subsample_for_bin
             200000, no regularisation, 1000 trees), fitted on 94 % of the filtered
             training rows and stopped early after 500 rounds without improvement on
             the other 6 % (`train_test_split`, test_size 0.06, random_state 123, cell
             25); the evaluation sets are the fit rows and the 6 %, in that order, as in
             cell 28. Prediction with the best iteration, as LightGBM 4 does by default.

Computed by the notebook but not reaching the submitted model, so not carried over:
date parts of `key` (cells 4–5, 17–18), the nearer-endpoint airport distances and their
categories, the distance categories and the 17 mean target encodings over train and test
rows (cells 19–20); the first `features` list of cell 27 is overwritten by the second
before the fit. Not carried over either: `nrows=2000000` (cell 1; a no-op on our training
part), gc calls, the commented float16 cast (cell 23), the alternative `lgb_params` (never
used), the submission file (cells 30–32), the validation predictions and the pickle
(cells 33–34).

Author bug repaired (05.11 t), as in the original's E71 run: cells 29, 33 and 34 call
`lgb_model`, the name of a commented-out `lgb.train` block; the only fitted model is
`model` of cell 28, so they use it.

Seeds: the split seed 123 stays fixed; the regressor's library default seeds are replaced
by the run's model seed. LightGBM 4 takes early stopping as a callback; nthread -1 is
capped at CES_N_JOBS.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), RMSE in
dollars, as the competition scores it; predictions are the fares.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "rinnqd/workshop-new-york-taxi-supcom"
COMPETITION = "new-york-city-taxi-fare-prediction"
TASK = "regression"
TARGET = "fare_amount"
METRIC = "rmse"
MSS_COLUMNS = ("pickup_datetime", "dropoff_longitude", "dropoff_latitude")  # 20.10/4
# The LightGBM settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "min_child_samples")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

COORDS = ["pickup_longitude", "pickup_latitude", "dropoff_longitude", "dropoff_latitude"]
CENTERS = [("nyc", 40.7141667, -74.0063889), ("jfk", 40.6441666667, -73.7822222222),
           ("ewr", 40.69, -74.175), ("lgr", 40.77, -73.87)]
FEATURES = ['pickup_longitude',
            'pickup_latitude', 'dropoff_longitude', 'dropoff_latitude',
            'distance', 'diff_lat', 'diff_long', 'pk_dist_nyc', 'pk_dist_jfk',
            'pk_dist_ewr', 'pk_dist_lgr', 'drop_dist_nyc', 'drop_dist_jfk',
            'drop_dist_ewr', 'drop_dist_lgr', 'pickup_longitude_cos',
            'pickup_longitude_sin', 'pickup_longitude_carre', 'pickup_latitude_cos',
            'pickup_latitude_sin', 'pickup_latitude_carre', 'dropoff_longitude_cos',
            'dropoff_longitude_sin', 'dropoff_longitude_carre',
            'dropoff_latitude_cos', 'dropoff_latitude_sin',
            'dropoff_latitude_carre', 'pickup_product', 'dropoff_product']
PARAMS: dict[str, Any] = {
    'boosting_type': 'gbdt', 'objective': 'regression', 'metric': 'rmse',
    'learning_rate': 0.1, 'num_leaves': 256, 'subsample': 0.7, 'subsample_freq': 1,
    'colsample_bytree': 0.7, 'min_child_weight': 0, 'subsample_for_bin': 200000,
    'min_split_gain': 0, 'reg_alpha': 0, 'reg_lambda': 0, 'n_estimators': 1000,
}


def train_filter(df: pd.DataFrame) -> pd.DataFrame:
    df = df[(df.fare_amount > 0) & (df.fare_amount < 200)]
    df = df[(df.passenger_count >= 0) & (df.passenger_count <= 8)]
    df = df[(df.pickup_longitude >= -74.5) & (df.pickup_longitude <= -72.8)]
    df = df[(df.pickup_latitude >= 40.5) & (df.pickup_latitude <= 41.8)]
    df = df[(df.dropoff_longitude >= -74.5) & (df.dropoff_longitude <= -72.8)]
    df = df[(df.dropoff_latitude >= 40.5) & (df.dropoff_latitude <= 41.8)]
    return df.dropna(how='any', axis='rows')


def distance(lat1: Any, lon1: Any, lat2: Any, lon2: Any) -> Any:
    p = 0.017453292519943295
    a = 0.5 - np.cos((lat2 - lat1) * p) / 2 + np.cos(lat1 * p) * np.cos(lat2 * p) * (1 - np.cos((lon2 - lon1) * p)) / 2
    return 0.6213712 * 12742 * np.arcsin(np.sqrt(a))


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 6–16, row by row; nothing is fitted."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X[COORDS].copy()
        df['distance'] = distance(df.pickup_latitude, df.pickup_longitude, df.dropoff_latitude, df.dropoff_longitude)
        df["diff_lat"] = abs(df.pickup_latitude - df.dropoff_latitude)
        df["diff_long"] = abs(df.pickup_longitude - df.dropoff_longitude)
        for name, lat, lon in CENTERS:
            df["pk_dist_" + name] = distance(df.pickup_latitude, df.pickup_longitude, lat, lon)
        for name, lat, lon in CENTERS:
            df["drop_dist_" + name] = distance(df.dropoff_latitude, df.dropoff_longitude, lat, lon)
        df.pickup_longitude = (df.pickup_longitude + 74.5).abs()
        df.pickup_latitude = (df.pickup_latitude - 40.5).abs()
        df.dropoff_longitude = (df.dropoff_longitude + 74.5).abs()
        df.dropoff_latitude = (df.dropoff_latitude - 40.5).abs()
        for col in COORDS:
            df[col + "_cos"] = np.cos(df[col])
            df[col + "_sin"] = np.sin(df[col])
            df[col + "_carre"] = df[col] * df[col]
        df["pickup_product"] = df.pickup_longitude * df.pickup_latitude
        df["dropoff_product"] = df.dropoff_longitude * df.dropoff_latitude
        return df[FEATURES]


class EarlyStoppedLGBM(RegressorMixin, BaseEstimator):
    """Cells 25 and 28: a 6 % split (seed 123) of the rows it is given for early stopping."""

    def __init__(self, max_depth: int = 10, min_child_samples: int = 200,
                 stopping_rounds: int = 500, valid_size: float = 0.06, valid_seed: int = 123,
                 random_state: int = 0) -> None:
        self.max_depth = max_depth
        self.min_child_samples = min_child_samples
        self.stopping_rounds = stopping_rounds
        self.valid_size = valid_size
        self.valid_seed = valid_seed
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "EarlyStoppedLGBM":
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=self.valid_size, random_state=self.valid_seed
        )
        self.model_ = lgb.LGBMRegressor(**PARAMS, max_depth=self.max_depth,
                                        min_child_samples=self.min_child_samples,
                                        nthread=N_JOBS, verbose=-1, random_state=self.random_state)
        self.model_.fit(X_train, y_train, eval_set=[(X_train, y_train), (X_val, y_val)],
                        callbacks=[lgb.early_stopping(self.stopping_rounds, verbose=False)])
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(X)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", EarlyStoppedLGBM())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    train = train_filter(frame.loc[~test])
    pipeline.fit(train.drop(columns=[TARGET]), train[TARGET])
    held = frame.loc[test]
    predicted = pipeline.predict(held.drop(columns=[TARGET]))
    metric = float(np.sqrt(mean_squared_error(held[TARGET], predicted)))
    return RunResult(metric, frame.index[test].to_numpy(), predicted)
