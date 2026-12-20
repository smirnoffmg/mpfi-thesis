"""CES adapter: Kaggle kernel salvarezgonz/nyc-taxi-duration-regression-lightgbm-ml-model (E70, 01.11.2026).

nyc-taxi-trip-duration: the duration of a taxi trip in seconds. The notebook's LightGBM
model re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell numbers
are those of nyc-taxi-duration-regression-lightgbm-ml-model.ipynb.

  rows     — the training rows the author keeps, chosen before the pipeline on the
             training part only (`author_rows`): after the features below, exact
             duplicate rows are dropped, target included (cell 32); then rows whose
             log2(trip_duration + 1) lies outside mean ± 3 sd, strictly (cells 34–35);
             then rows whose log2(distance in metres + 1) lies outside mean ± 3 sd of the
             rows left (cells 37–39). The holdout keeps every row, as the author's test.
  features — nothing fitted (`AuthorFeatures`): id dropped (cell 15); hour, minute,
             day of week and month of pickup_datetime (cell 21), minute of the day made
             and dropped again (cells 21, 42), pickup_datetime dropped (cell 23); geodesic
             distance between pickup and dropoff by geopy, in km (cell 25), times 1000 and
             log2(x + 1) (cells 37, 39); store_and_fwd_flag N/Y → 0/1 (cell 27). Columns in
             the author's order.
  model    — LGBMRegressor(objective='regression', metric='rmse'), defaults otherwise
             (cell 46), trained on log2(trip_duration + 1) (cell 34); predictions turned back
             with 2 ** x by math.pow (cell 51) — the author's inverse omits the − 1 of the
             forward transform; kept.

Not carried over: the profile report (cell 5), prints, plots and the correlation matrix
(cells 9–19, 34 and 38 plots, 41), the train/test csv cache (cells 25, 29: on a first run
it is written, not read), the train RMSE (cell 46) and the submission file (cells 50–52).
dropoff_datetime is not in the competition frame (TRAIN_ONLY); the author drops it unused.
The model has no random step: no bagging, no feature sampling; its seed changes nothing.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
RMSLE, the competition's own; predictions are durations in seconds.
"""

import math
import os
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from geopy import distance
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import mean_squared_log_error
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "salvarezgonz/nyc-taxi-duration-regression-lightgbm-ml-model"
COMPETITION = "nyc-taxi-trip-duration"
TASK = "regression"
TARGET = "trip_duration"
METRIC = "rmsle"
MSS_COLUMNS = ("pickup_longitude", "dropoff_latitude", "pickup_latitude")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


def _get_distance(row: Any) -> float:
    pick = (row.pickup_latitude, row.pickup_longitude)
    drop = (row.dropoff_latitude, row.dropoff_longitude)
    return float(distance.geodesic(pick, drop).km)


def _features_km(X: pd.DataFrame) -> pd.DataFrame:
    """Cells 15–27: the author's columns, distance still in km."""
    df = X.drop(columns=["id"], errors="ignore").copy()
    pickup = pd.to_datetime(df["pickup_datetime"])
    df["hour"] = pickup.dt.hour
    df["minute"] = pickup.dt.minute
    df["day_week"] = pickup.dt.dayofweek
    df["month"] = pickup.dt.month
    df = df.drop(columns=["pickup_datetime"])
    df["distance"] = df.apply(_get_distance, axis=1)
    df["store_and_fwd_flag"] = df["store_and_fwd_flag"].replace({"N": 0, "Y": 1}).infer_objects()
    return df


def _log2_metres(km: pd.Series) -> pd.Series:
    return np.log2(km * 1000 + 1)


def _inside_3sd(values: pd.Series) -> pd.Series:
    mean, sd = values.mean(), values.std()
    return (values > mean - 3 * sd) & (values < mean + 3 * sd)


def author_rows(train: pd.DataFrame) -> pd.DataFrame:
    """Cells 32–39: duplicates, then target outliers, then distance outliers, on training rows."""
    df = _features_km(train)
    df = df[~df.duplicated(keep="first")]
    df = df[_inside_3sd(np.log2(df[TARGET] + 1))]
    df = df[_inside_3sd(_log2_metres(df["distance"]))]
    return train.loc[df.index]


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 15–27, 37, 39, 42; nothing is fitted."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = _features_km(X.drop(columns=[TARGET], errors="ignore"))
        df["distance"] = _log2_metres(df["distance"])
        return df


def log2_plus_one(y: Any) -> Any:
    return np.log2(np.asarray(y) + 1)


def revert_log2(x: Any) -> Any:
    return np.vectorize(lambda v: math.pow(2, v))(x)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    model = lgb.LGBMRegressor(objective="regression", metric="rmse", random_state=0,
                              n_jobs=N_JOBS, verbose=-1)
    return Pipeline([
        ("features", AuthorFeatures()),
        ("model", TransformedTargetRegressor(regressor=model, func=log2_plus_one,
                                             inverse_func=revert_log2, check_inverse=False)),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = author_rows(frame.loc[~test]), frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    pipeline.fit(train.drop(columns=[TARGET]), train[TARGET].to_numpy())
    predicted = pipeline.predict(held.drop(columns=[TARGET]))
    metric = np.sqrt(mean_squared_log_error(held[TARGET].to_numpy(), np.clip(predicted, 0, None)))
    return RunResult(float(metric), held.index.to_numpy(), predicted)
