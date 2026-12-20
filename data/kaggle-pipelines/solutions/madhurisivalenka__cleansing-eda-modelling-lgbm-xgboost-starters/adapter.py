"""CES adapter: Kaggle kernel madhurisivalenka/cleansing-eda-modelling-lgbm-xgboost-starters (E70, 31.10.2026).

new-york-city-taxi-fare-prediction: the fare of a taxi ride. The notebook's XGBoost
model re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell
numbers are those of cleansing-eda-modelling-lgbm-xgboost-starters.ipynb.

  features — row by row, on training and holdout rows alike: the haversine distance in
             km between pickup and dropoff, H_Distance (cells 49–50); year, month, day,
             day of week and hour of pickup_datetime (cells 41–42, 56); key and
             pickup_datetime dropped (cell 138). Column order is the author's.
  model    — the author's cleaning of the training rows, which needs the fare and so
             sits in the model step, then the model:
               rows with a gap dropped (cell 9); negative fares (14); 208 passengers
               (20); pickup and dropoff latitude outside ±90, pickup longitude outside
               ±180 (26, 31, 35); zero pickup or zero dropoff coordinates with zero fare
               (83, 87); beyond 200 km with a fare, the distance set to
               (fare − 2.5)/1.56 (91–97); zero distance and zero fare dropped (105);
               zero distance, fare under 2.5, 6–20 h on days 1–5 dropped (108–109);
               a distance with zero fare, the fare set to distance·1.56 + 2.5 (116–121);
               zero distance with fare above 3, the distance set from the fare
               (125–133). Each rule sees the rows the earlier ones left, as in the
               notebook.
             XGBoost, reg:squarederror (the author's reg:linear), max_depth 7,
             learning rate 0.05 (the author's dict also sets eta 1; learning_rate, set
             after it, wins), 50 rounds, everything else default (cells 160–165).

Not carried over: listing ../input (cell 0), shapes, heads, describes and plots (cells
3–8, 10–13, 15–19, 21–25, 27–30, 32–34, 36–37, 39, 43–46, 51–54, 57–80, 82, 84–86, 88–89,
92, 94, 96, 98–103, 106, 110–112, 115, 117–118, 120, 122–124, 126–128, 131, 134–137,
139–146), the checks on the test rows that change nothing (85, 89), the rows kept by the
author's own reasoning (111–112), the random forest (147) and LightGBM (150–158)
submissions and the submission files (148, 158, 166). The notebook writes three
submissions and names none as chosen; the last one, XGBoost, is carried over (21.10/1).
The author reads the first 10 million rows; here the competition frame of `check-data`.

Today's xgboost (20.10/7): reg:linear is reg:squarederror, `silent` is no parameter,
the trees are hist. The author sets no seed and samples nothing, so the model seed
changes nothing; it is passed as random_state.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
RMSE (the competition's), predictions are fares.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "madhurisivalenka/cleansing-eda-modelling-lgbm-xgboost-starters"
COMPETITION = "new-york-city-taxi-fare-prediction"
TASK = "regression"
TARGET = "fare_amount"
METRIC = "rmse"
MSS_COLUMNS = ("pickup_datetime", "dropoff_longitude", "dropoff_latitude")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


def _haversine(df: pd.DataFrame) -> pd.Series:
    R = 6371
    phi1 = np.radians(df['pickup_latitude'])
    phi2 = np.radians(df['dropoff_latitude'])
    delta_phi = np.radians(df['dropoff_latitude'] - df['pickup_latitude'])
    delta_lambda = np.radians(df['dropoff_longitude'] - df['pickup_longitude'])
    a = np.sin(delta_phi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(delta_lambda / 2.0) ** 2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    return R * c


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 41–56 and 138: distance and pickup time parts, row by row."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        pickup = pd.to_datetime(df['pickup_datetime'])
        df['H_Distance'] = _haversine(df)
        df['Year'] = pickup.dt.year
        df['Month'] = pickup.dt.month
        df['Date'] = pickup.dt.day
        df['Day of Week'] = pickup.dt.dayofweek
        df['Hour'] = pickup.dt.hour
        return df.drop(['key', 'pickup_datetime'], axis=1)


def _drop(df: pd.DataFrame, mask: pd.Series) -> pd.DataFrame:
    return df.drop(df[mask].index, axis=0)


def author_cleaning(train: pd.DataFrame) -> pd.DataFrame:
    """Cells 9–133 on the training rows, fare included, in the author's order."""
    train = _drop(train, train.isnull().any(axis=1))
    train = _drop(train, train['fare_amount'] < 0)
    train = _drop(train, train['passenger_count'] == 208)
    train = _drop(train, (train['pickup_latitude'] < -90) | (train['pickup_latitude'] > 90))
    train = _drop(train, (train['pickup_longitude'] < -180) | (train['pickup_longitude'] > 180))
    train = _drop(train, (train['dropoff_latitude'] < -90) | (train['dropoff_latitude'] > 90))
    zero_pickup = (train['pickup_latitude'] == 0) & (train['pickup_longitude'] == 0)
    with_dropoff = (train['dropoff_latitude'] != 0) & (train['dropoff_longitude'] != 0)
    train = _drop(train, zero_pickup & with_dropoff & (train['fare_amount'] == 0))
    with_pickup = (train['pickup_latitude'] != 0) & (train['pickup_longitude'] != 0)
    zero_dropoff = (train['dropoff_latitude'] == 0) & (train['dropoff_longitude'] == 0)
    train = _drop(train, with_pickup & zero_dropoff & (train['fare_amount'] == 0))
    train = train.copy()
    far = (train['H_Distance'] > 200) & (train['fare_amount'] != 0)
    train.loc[far, 'H_Distance'] = (train.loc[far, 'fare_amount'] - 2.50) / 1.56
    train = _drop(train, (train['H_Distance'] == 0) & (train['fare_amount'] == 0))
    weekday = (train['Day of Week'] >= 1) & (train['Day of Week'] <= 5)
    rush = (train['Hour'] >= 6) & (train['Hour'] <= 20)
    train = _drop(train, rush & weekday & (train['H_Distance'] == 0) & (train['fare_amount'] < 2.5))
    train = train.copy()
    unpaid = (train['H_Distance'] != 0) & (train['fare_amount'] == 0)
    train.loc[unpaid, 'fare_amount'] = train.loc[unpaid, 'H_Distance'] * 1.56 + 2.50
    standing = (train['H_Distance'] == 0) & (train['fare_amount'] > 3.0)
    train.loc[standing, 'H_Distance'] = (train.loc[standing, 'fare_amount'] - 2.50) / 1.56
    return train


class CleanedFit(RegressorMixin, BaseEstimator):
    """The author's cleaning of the training rows, then the model on what is left."""

    def __init__(self, model: Any = None) -> None:
        self.model = model

    def fit(self, X: pd.DataFrame, y: Any) -> "CleanedFit":
        train = author_cleaning(X.assign(fare_amount=np.asarray(y, dtype=float)))
        self.model_ = clone(self.model).fit(train.drop(columns=['fare_amount']), train['fare_amount'].to_numpy())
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
    model = XGBRegressor(objective='reg:squarederror', max_depth=7, learning_rate=0.05,
                         n_estimators=50, eval_metric='rmse', n_jobs=N_JOBS)
    return Pipeline([("features", AuthorFeatures()), ("model", CleanedFit(model))])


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
