"""CES adapter: Kaggle kernel opanichev/lightgbm-regressor (E70 rules, transfer of 03.11.2026).

nyc-taxi-trip-duration: the duration of a taxi trip in seconds. The author's script
re-expressed as a scikit-learn Pipeline; the script is not executed. Line numbers are
those of lightgbm-regressor.py.

  features — extract_features (lines 24–37), nothing fitted: haversine distance in km
             (haversine package), Euclidean distance in degrees and its log(1 + x),
             month, hour and minutes cut from the pickup_datetime string, is_weekend
             (dayofweek // 4 == 1, i.e. Friday to Sunday), weekday, the author's
             holiday and day-before-holiday flags (US federal holidays written as
             month/day/weekday rules; the operator precedence of the September/August
             clause in line 35, `A or B and C`, is kept as written). The columns of the
             model are those of lines 48 and 55: id, pickup_datetime, store_and_fwd_flag
             and the target dropped, in the order the author's frame has them.
  model    — the mean of five LightGBM boosters (lines 60–95): gbdt, regression on
             log(trip_duration), max_depth 6, learning rate 0.1, 100 rounds, each fitted
             on 90 % of the training rows (train_test_split test_size 0.10, random_state
             i, i = 0..4); each booster's prediction is exp'ed, a negative one set to the
             training median (never fires), and the five are averaged.

Early stopping is not carried over, as it never ran for the author. The params ask for
`early_stopping_round: 20` on `metric: 'rmsle'`, but LightGBM has no metric of that name
(an unknown name is skipped, metric.cpp and c_api.cpp of v2.0.4 and today), so nothing
is evaluated on the 10 % split. The kernel last ran on 2017-07-21 (Kaggle API), when the
current release was v2.0.4 (tag 2017-06-30): its engine.py does not read
early_stopping_round from params (that came with PR #806, merged 2017-08-18), and the
C++ side stops early only in the CLI loop (GBDT::TrainOneIter is called with is_eval
false from the C API). So each booster trained all 100 rounds. LightGBM 4 turns the
param into a callback that raises for want of a metric; dropping the param (here and
in the E71 original, patches.md) restores the author's 100 rounds.

Seeds: the author fixes the five splits (random_state 0..4) and leaves LightGBM's own
seeds at their defaults (no bagging or feature sampling is set). The model seed s moves
the splits to random_state 5s + i, so seed 0 is the author's run; LightGBM's seeds stay
at the author's defaults.

Vectorised, same values: the author computes the date parts by splitting strings and
the holiday flags with row-wise DataFrame.apply; here they are column operations on the
same parsed integers (the feature matrix equals the author's code on the whole frame,
bit for bit). The haversine distance stays a per-row call of haversine.haversine:
the package's numpy kernel differs from it by one ulp in 37 of 100 000 rows.
The frame has no dropoff_datetime (a train-only column, `kaggle_frame` TRAIN_ONLY); the
author drops it before the model anyway.

Not carried over: the printouts and the author's validation RMSLE (lines 45, 52–57,
81–86, 93; the 10 % splits are still left out of each booster's fit), the random
and numpy global seeds (lines 11–13; nothing draws from them), the submission file
(lines 97–101). The author's rmsle helper adds 1 before log1p; only the printout used it.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
LightGBM 4 takes verbose_eval as a callback and stops early on a param the author's
LightGBM ignored (above); haversine 2.x uses the mean Earth radius
6371.0088 km where the 2017 package (0.4.5) used 6371.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
RMSLE on the predicted durations.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import haversine
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.metrics import mean_squared_log_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "opanichev/lightgbm-regressor"
COMPETITION = "nyc-taxi-trip-duration"
TASK = "regression"
TARGET = "trip_duration"
METRIC = "rmsle"
MSS_COLUMNS = ("pickup_longitude", "dropoff_latitude", "pickup_latitude")  # 20.10/4
# The LightGBM settings live inside the five-booster wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "learning_rate")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
DROPPED = ["id", "pickup_datetime", "dropoff_datetime", "store_and_fwd_flag", TARGET]


def _holiday(month: pd.Series, day: pd.Series, weekday: pd.Series) -> pd.Series:
    """Line 34."""
    def week(m: int, first: int, last: int, wd: int) -> pd.Series:
        return (month == m) & (day >= first) & (day <= last) & (weekday == wd)

    flag = (((month == 1) & (day == 1)) | ((month == 7) & (day == 4))
            | ((month == 11) & (day == 11)) | ((month == 12) & (day == 25))
            | week(1, 15, 21, 0) | week(2, 15, 21, 0) | week(5, 25, 31, 0)
            | week(9, 1, 7, 0) | week(10, 8, 14, 0) | week(11, 22, 28, 3))
    return flag.astype(np.int64)


def _day_before_holiday(month: pd.Series, day: pd.Series, weekday: pd.Series) -> pd.Series:
    """Line 35; `(Sep 1–6) or (Aug 31) and Sunday` binds as `Sep 1–6 or (Aug 31 and Sunday)`."""
    def week(m: int, first: int, last: int, wd: int) -> pd.Series:
        return (month == m) & (day >= first) & (day <= last) & (weekday == wd)

    flag = (((month == 12) & (day == 31)) | ((month == 7) & (day == 3))
            | ((month == 11) & (day == 10)) | ((month == 12) & (day == 24))
            | week(1, 14, 20, 6) | week(2, 14, 20, 6) | week(5, 24, 30, 6)
            | ((month == 9) & (day >= 1) & (day <= 6))
            | ((month == 8) & (day == 31) & (weekday == 6))
            | week(10, 7, 13, 6) | week(11, 21, 27, 2))
    return flag.astype(np.int64)


def extract_features(X: pd.DataFrame) -> pd.DataFrame:
    """Lines 24–37 and the column choice of lines 48 and 55."""
    df = X.copy()
    points = zip(df["pickup_latitude"], df["pickup_longitude"],
                 df["dropoff_latitude"], df["dropoff_longitude"], strict=True)
    df["hdistance"] = [
        haversine.haversine((plat, plon), (dlat, dlon)) for plat, plon, dlat, dlon in points
    ]
    df["distance"] = np.sqrt(np.power(df["dropoff_longitude"] - df["pickup_longitude"], 2)
                             + np.power(df["dropoff_latitude"] - df["pickup_latitude"], 2))
    df["log_distance"] = np.log(df["distance"] + 1)
    stamp = df["pickup_datetime"].astype(str)
    date, time = stamp.str.split(" ").str[0], stamp.str.split(" ").str[1]
    df["month"] = date.str.split("-").str[1].astype(np.int64)
    day = date.str.split("-").str[2].astype(np.int64)
    df["hour"] = time.str.split(":").str[0].astype(np.int64)
    df["minutes"] = time.str.split(":").str[1].astype(np.int64)
    weekday = pd.to_datetime(stamp).dt.dayofweek
    df["is_weekend"] = (weekday // 4 == 1).astype(float)
    df["weekday"] = weekday
    df["is_holyday"] = _holiday(df["month"], day, weekday)
    df["is_day_before_holyday"] = _day_before_holiday(df["month"], day, weekday)
    return df.drop(columns=DROPPED, errors="ignore")


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Lines 24–55; nothing is fitted."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return extract_features(X)


class FiveSplitLightGBM(RegressorMixin, BaseEstimator):
    """Lines 49–95: five boosters on log duration, each fitted on its own 90 % of the rows."""

    def __init__(self, n_iters: int = 5, n_estimators: int = 100, max_depth: int = 6,
                 learning_rate: float = 0.1, random_state: int = 0) -> None:
        self.n_iters = n_iters
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.random_state = random_state

    def _params(self) -> dict[str, Any]:
        return {"boosting_type": "gbdt", "objective": "regression",
                "max_depth": self.max_depth, "learning_rate": self.learning_rate,
                "verbose": -1, "num_threads": N_JOBS}

    def fit(self, X: pd.DataFrame, y: Any) -> "FiveSplitLightGBM":
        features = np.array(X)
        durations = np.asarray(y)
        target = np.log(durations)
        self.median_ = float(np.median(durations))
        self.boosters_ = []
        for i in range(self.n_iters):
            x_fit, _, y_fit, _ = train_test_split(
                features, target, test_size=0.10, random_state=self.n_iters * self.random_state + i
            )
            booster = lgb.train(self._params(), lgb.Dataset(x_fit, label=y_fit), self.n_estimators)
            self.boosters_.append(booster)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        features = np.array(X)
        predictions = []
        for booster in self.boosters_:
            preds = np.exp(booster.predict(features))
            preds[preds < 0] = self.median_
            predictions.append(preds)
        return np.mean(predictions, axis=0)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", FiveSplitLightGBM())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    predicted = pipeline.predict(features.loc[test])
    metric = float(np.sqrt(mean_squared_log_error(frame.loc[test, TARGET], predicted)))
    return RunResult(metric, frame.index[test].to_numpy(), predicted)
