"""CES adapter: Kaggle kernel jinbonnie/subfinal (E70, 01.11.2026).

nyc-taxi-trip-duration: the duration of a taxi trip in seconds, scored by RMSLE. The
notebook's XGBoost model re-expressed as a scikit-learn Pipeline; the notebook is not
executed. Cell numbers are those of subfinal.ipynb.

  rows     — training rows only, as the author filters train and never test (`author_rows`,
             applied in `run` before fitting): haversine distance below 200 km (cells 9,
             12), then speed = distance / trip_duration below 30 (cells 13, 15).
  features — pickup_datetime parsed; month, ISO week, weekday, hour and minute of the day
             (hour · 60 + minute) of the pickup (cell 7); one-hot N and Y of
             store_and_fwd_flag (cell 8); haversine distance in km (cell 9) and bearing in
             degrees (cell 10); the fourteen columns of cell 16 in their order (cell 17).
  model    — xgb.train (reg:linear, max_depth 10, eta 0.05, subsample 0.8,
             colsample_bylevel 1, min_child_weight 10; cell 19) on log1p(trip_duration)
             (cell 17), up to 1000 rounds, stopping after 100 without gain on the RMSE of
             the evaluation set: train_test_split (random_state 1) sets a fifth of the rows
             aside, the model is trained on the rest, and 60 % of that fifth (a second split,
             random_state 1, test_size 0.4) is the evaluation set (cells 18–19); prediction
             by Booster.predict on all trees, returned as exp(p) − 1 (cells 21–22).

Seeds: the author seeds both splits with 1 and leaves xgboost at its default seed 0.
Model seed s gives both splits 1 + s and xgboost seed s; s = 0 is the author's run.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
`Series.dt.week` is gone from pandas, `dt.isocalendar().week` is the same ISO week;
xgboost's default tree method is hist, where the author's was exact/approx. Settings
the author left unset take today's defaults in both; drift is not a transfer error.

Not carried over: the unzipping and `train.info()` (cells 2–4, 6), the boxplots (cells
11, 14), the one-hot columns of vendor_id (cell 8; not in cell 16), the score print
(cell 20) and the submission file (cell 23); the imports of cell 1 (matplotlib, KMeans,
KNeighborsClassifier, RandomUnderSampler, seaborn, IPython) are used nowhere.
dropoff_datetime is not in the frame (cell 7 drops it; the test has no such column).
The notebook's nthread 3 is CES_N_JOBS here.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), RMSLE and
predicted durations on it.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.metrics import mean_squared_log_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "jinbonnie/subfinal"
COMPETITION = "nyc-taxi-trip-duration"
TASK = "regression"
TARGET = "trip_duration"
METRIC = "rmsle"
MSS_COLUMNS = ("pickup_longitude", "dropoff_latitude", "pickup_latitude")  # 20.10/4
# The booster's settings live inside the xgb.train wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "min_child_weight")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
FEATURE_COLS = ['passenger_count', 'pickup_longitude', 'pickup_latitude',
                'dropoff_longitude', 'dropoff_latitude',
                'N', 'Y', 'month', 'week', 'weekday', 'hour',
                'minute_oftheday', 'distance', 'direction']
COORDS = ['pickup_latitude', 'pickup_longitude', 'dropoff_latitude', 'dropoff_longitude']


def ft_haversine_distance(lat1: Any, lng1: Any, lat2: Any, lng2: Any) -> Any:
    lat1, lng1, lat2, lng2 = map(np.radians, (lat1, lng1, lat2, lng2))
    AVG_EARTH_RADIUS = 6371
    lat = lat2 - lat1
    lng = lng2 - lng1
    d = np.sin(lat * 0.5) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(lng * 0.5) ** 2
    return 2 * AVG_EARTH_RADIUS * np.arcsin(np.sqrt(d))


def ft_degree(lat1: Any, lng1: Any, lat2: Any, lng2: Any) -> Any:
    lng_delta_rad = np.radians(lng2 - lng1)
    lat1, lng1, lat2, lng2 = map(np.radians, (lat1, lng1, lat2, lng2))
    y = np.sin(lng_delta_rad) * np.cos(lat2)
    x = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(lng_delta_rad)
    return np.degrees(np.arctan2(y, x))


def _coords(df: pd.DataFrame) -> list[np.ndarray]:
    return [df[c].values for c in COORDS]


def author_rows(train: pd.DataFrame) -> pd.DataFrame:
    """Cells 9, 12, 13, 15: the training rows the author keeps."""
    distance = ft_haversine_distance(*_coords(train))
    train = train[distance < 200]
    speed = ft_haversine_distance(*_coords(train)) / train[TARGET]
    return train[speed < 30]


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 7–10 and 16: time, flag, distance and bearing; nothing is fitted."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        pickup = pd.to_datetime(df['pickup_datetime'])
        df['month'] = pickup.dt.month
        df['week'] = pickup.dt.isocalendar().week
        df['weekday'] = pickup.dt.weekday
        df['hour'] = pickup.dt.hour
        df['minute_oftheday'] = df['hour'] * 60 + pickup.dt.minute
        df['N'] = df['store_and_fwd_flag'] == 'N'
        df['Y'] = df['store_and_fwd_flag'] == 'Y'
        df['distance'] = ft_haversine_distance(*_coords(df))
        df['direction'] = ft_degree(*_coords(df))
        return df[FEATURE_COLS]


class EarlyStoppedBooster(RegressorMixin, BaseEstimator):
    """Cells 17–22: log1p target, two splits, xgb.train stopping on the second."""

    def __init__(self, max_depth: int = 10, eta: float = 0.05, subsample: float = 0.8,
                 min_child_weight: float = 10, num_boost_round: int = 1000,
                 stopping_rounds: int = 100, split_seed: int = 1, random_state: int = 0) -> None:
        self.max_depth = max_depth
        self.eta = eta
        self.subsample = subsample
        self.min_child_weight = min_child_weight
        self.num_boost_round = num_boost_round
        self.stopping_rounds = stopping_rounds
        self.split_seed = split_seed
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "EarlyStoppedBooster":
        y_all = np.log1p(pd.Series(np.asarray(y), index=X.index))
        seed = self.split_seed + self.random_state
        x_train, x_valid, y_train, y_valid = train_test_split(X, y_all, test_size=0.2, random_state=seed)
        Xcv, _, Zcv, _ = train_test_split(x_valid, y_valid, test_size=0.4, random_state=seed)
        data_tr = xgb.DMatrix(x_train, label=y_train)
        data_cv = xgb.DMatrix(Xcv, label=Zcv)
        parms = {'max_depth': self.max_depth, 'objective': 'reg:linear', 'eta': self.eta,
                 'subsample': self.subsample, 'colsample_bylevel': 1,
                 'min_child_weight': self.min_child_weight, 'nthread': N_JOBS,
                 'seed': self.random_state}
        self.booster_ = xgb.train(parms, data_tr, num_boost_round=self.num_boost_round,
                                  evals=[(data_tr, 'train'), (data_cv, 'valid')],
                                  early_stopping_rounds=self.stopping_rounds, maximize=False,
                                  verbose_eval=False)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.exp(self.booster_.predict(xgb.DMatrix(X))) - 1


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", EarlyStoppedBooster())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = author_rows(frame.loc[~test]), frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    pipeline.fit(train.drop(columns=[TARGET]), train[TARGET].to_numpy())
    predicted = pipeline.predict(held.drop(columns=[TARGET]))
    metric = np.sqrt(mean_squared_log_error(held[TARGET].to_numpy(), np.clip(predicted, 0, None)))
    return RunResult(float(metric), held.index.to_numpy(), predicted)
