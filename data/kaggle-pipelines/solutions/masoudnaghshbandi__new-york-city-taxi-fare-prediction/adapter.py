"""CES adapter: Kaggle kernel masoudnaghshbandi/new-york-city-taxi-fare-prediction (E70, 03.11.2026).

new-york-city-taxi-fare-prediction: the fare of a taxi ride. The notebook's XGBoost
model re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell
numbers are those of new-york-city-taxi-fare-prediction.ipynb.

  features — key and pickup_datetime dropped (cells 18–19 on train, 33 and 37 on test);
             the four coordinates and passenger_count go to the model as they are, in
             the author's column order.
  model    — the author's cleaning of the training rows, which needs the fare and so
             sits in the model step, then the model:
               rows with a gap dropped (cell 10); zero pickup longitude, pickup
               latitude, dropoff longitude, dropoff latitude, 208 passengers, more than
               5 and 0 passengers dropped, one after another (cell 15); gaps again and
               pickup, then dropoff, outside longitude −75…−72 or latitude 40…42
               dropped (cell 21).
             The author's split of what is left, 80 % to fit and 20 % to print RMSE,
             random_state 12 (cell 24); XGBRegressor reg:squarederror (the author's
             reg:linear), 400 trees, everything else default, fitted on the 80 %
             (cells 27–28). The author's seed 123 is the model seed here.

Not carried over: listing ../input (cell 0), plotting imports (cell 2), shapes, heads,
describes and null counts (cells 5–6, 8, 11–12, 14, 17, 22, 34, 36, 41, 44),
`pip install haversine` (cell 13; nothing imports it), the StandardScaler (cells 25–26,
38: fit_transform's output is never assigned, the model sees unscaled columns), the RMSE
print on the author's 20 % (cells 29–30) and the submission file (cells 40, 42–43, 45).
The author reads the first million rows; here the competition frame of `check-data`.

Not carried over either, by decision 02.11 (e): cell 35 drops test rows with a gap or with
coordinates outside the box, and cell 43 then puts the shorter prediction into the full
test frame. On our holdout such rows exist, so the original fails there with a length
mismatch; the same patch, predicting every holdout row (xgboost takes the gaps as
missing), is in the adapter and in the original (original-env/patches.md).

Today's xgboost (20.10/7): reg:linear is reg:squarederror, trees are hist. Nothing is
subsampled, so the seed changes nothing; it is passed as random_state.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
RMSE (the competition's), predictions are fares.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "masoudnaghshbandi/new-york-city-taxi-fare-prediction"
COMPETITION = "new-york-city-taxi-fare-prediction"
TASK = "regression"
TARGET = "fare_amount"
METRIC = "rmse"
MSS_COLUMNS = ("pickup_datetime", "dropoff_longitude", "dropoff_latitude")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


class DropColumns(BaseEstimator, TransformerMixin):
    """Cells 18–19, 33, 37: key and pickup_datetime dropped."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "DropColumns":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.drop(['key', 'pickup_datetime'], axis=1, errors='ignore')


def author_cleaning(train: pd.DataFrame) -> pd.DataFrame:
    """Cells 10, 15 and 21 on the training rows, fare included, in the author's order."""
    train = train.dropna(how='any', axis='rows')
    train = train.drop(train[train['pickup_longitude'] == 0].index, axis=0)
    train = train.drop(train[train['pickup_latitude'] == 0].index, axis=0)
    train = train.drop(train[train['dropoff_longitude'] == 0].index, axis=0)
    train = train.drop(train[train['dropoff_latitude'] == 0].index, axis=0)
    train = train.drop(train[train['passenger_count'] == 208].index, axis=0)
    train = train.drop(train[train['passenger_count'] > 5].index, axis=0)
    train = train.drop(train[train['passenger_count'] == 0].index, axis=0)
    train = train.dropna()
    train = train.drop(train.index[(train.pickup_longitude < -75) |
                                   (train.pickup_longitude > -72) |
                                   (train.pickup_latitude < 40) |
                                   (train.pickup_latitude > 42)])
    train = train.drop(train.index[(train.dropoff_longitude < -75) |
                                   (train.dropoff_longitude > -72) |
                                   (train.dropoff_latitude < 40) |
                                   (train.dropoff_latitude > 42)])
    return train


class CleanedSplitFit(RegressorMixin, BaseEstimator):
    """Cells 10–28: the author's cleaning, then the model on 80 % of what is left."""

    def __init__(self, model: Any = None, test_size: float = 0.2, split_state: int = 12) -> None:
        self.model = model
        self.test_size = test_size
        self.split_state = split_state

    def fit(self, X: pd.DataFrame, y: Any) -> "CleanedSplitFit":
        train = author_cleaning(X.assign(fare_amount=np.asarray(y, dtype=float)))
        X_fit, _, y_fit, _ = train_test_split(
            train.drop('fare_amount', axis=1), train['fare_amount'],
            test_size=self.test_size, random_state=self.split_state,
        )
        self.model_ = clone(self.model).fit(X_fit, y_fit)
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
    model = XGBRegressor(objective='reg:squarederror', n_estimators=400, random_state=123,
                         n_jobs=N_JOBS)
    return Pipeline([("features", DropColumns()), ("model", CleanedSplitFit(model))])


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
