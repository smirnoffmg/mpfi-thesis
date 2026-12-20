"""CES adapter: Kaggle kernel sanket30/bayesian-optimization-with-xgb-hyperparameter (E70, 31.10.2026).

new-york-city-taxi-fare-prediction: the fare of a taxi ride. The notebook's XGBoost
model re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell
numbers are those of bayesian-optimization-with-xgb-hyperparameter.ipynb.

  features — row by row, on training and holdout rows alike: pickup_datetime cut to
             minutes and parsed as UTC with the author's format (cells 5, 26); hour,
             day, month, year; pickup_datetime dropped; Manhattan distances (cell 9)
             of the pickup to the city centre and of pickup and dropoff to JFK, EWR and
             LaGuardia, longitude and latitude differences, and the trip's own
             Manhattan distance (cell 11). key is not read (cell 3 reads columns 1–7,
             cell 26 makes it the index). Column order is the author's.
  model    — what the author does to the training rows, which needs the fare and so
             sits in the model step:
               rows with a gap dropped; pickup and dropoff longitude in [−75, −73],
               latitude in [40, 42], passengers in [0, 8], fare in [0, 250] kept
               (cell 7); then a quarter of the rows set aside by train_test_split
               (cell 15) — the author's model is fitted on the other three quarters,
               the quarter only prints his RMSE (cell 22).
             XGBoost with the author's fixed parameters (cell 20: max_depth 12, gamma
             0.001, min_child_weight 8.740952582296343, max_delta_step 10, subsample
             0.4, colsample_bytree 1.0), 250 rounds, everything else default (cell 22).

Not carried over: the matplotlib import and the feature-importance plot (cells 1, 24),
the unused imports of lightgbm and bayes_opt (cell 13), the Bayesian search, commented
out by the author (cells 17–18; its result is the dict of cell 20), the RMSE prints on
the author's quarter and on his training rows (cell 22), the submission file (cell 28).
The author reads the first 2 million rows; here the competition frame of `check-data`.
The holdout rows are not cleaned, as the author's test rows are not (cell 26).

Seeds: the author seeds neither the split of cell 15 nor XGBoost (its default seed is
0); here both take the model seed. The kernel ran on a GPU but sets no tree_method, so
it trained on the CPU; today's xgboost (20.10/7) builds hist trees.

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

NAME = "sanket30/bayesian-optimization-with-xgb-hyperparameter"
COMPETITION = "new-york-city-taxi-fare-prediction"
TASK = "regression"
TARGET = "fare_amount"
METRIC = "rmse"
MSS_COLUMNS = ("pickup_datetime", "dropoff_longitude", "dropoff_latitude")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

NYC = (-74.0063889, 40.7141667)
JFK = (-73.7822222222, 40.6441666667)
EWR = (-74.175, 40.69)
LGR = (-73.87, 40.77)


def dist(pickup_lat: Any, pickup_long: Any, dropoff_lat: Any, dropoff_long: Any) -> Any:
    return np.abs(dropoff_lat - pickup_lat) + np.abs(dropoff_long - pickup_long)


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 3, 5, 9, 11 and 26: time parts and Manhattan distances, row by row."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        data = X.drop(columns=['key'], errors='ignore').copy()
        data['pickup_datetime'] = data['pickup_datetime'].str.slice(0, 16)
        data['pickup_datetime'] = pd.to_datetime(data['pickup_datetime'], utc=True, format='%Y-%m-%d %H:%M')
        data['hour'] = data['pickup_datetime'].dt.hour
        data['day'] = data['pickup_datetime'].dt.day
        data['month'] = data['pickup_datetime'].dt.month
        data['year'] = data['pickup_datetime'].dt.year
        data = data.drop('pickup_datetime', axis=1)
        data['distance_to_center'] = dist(NYC[1], NYC[0], data['pickup_latitude'], data['pickup_longitude'])
        data['pickup_distance_to_jfk'] = dist(JFK[1], JFK[0], data['pickup_latitude'], data['pickup_longitude'])
        data['dropoff_distance_to_jfk'] = dist(JFK[1], JFK[0], data['dropoff_latitude'], data['dropoff_longitude'])
        data['pickup_distance_to_ewr'] = dist(EWR[1], EWR[0], data['pickup_latitude'], data['pickup_longitude'])
        data['dropoff_distance_to_ewr'] = dist(EWR[1], EWR[0], data['dropoff_latitude'], data['dropoff_longitude'])
        data['pickup_distance_to_lgr'] = dist(LGR[1], LGR[0], data['pickup_latitude'], data['pickup_longitude'])
        data['dropoff_distance_to_lgr'] = dist(LGR[1], LGR[0], data['dropoff_latitude'], data['dropoff_longitude'])
        data['long_dist'] = data['pickup_longitude'] - data['dropoff_longitude']
        data['lat_dist'] = data['pickup_latitude'] - data['dropoff_latitude']
        data['dist'] = dist(data['pickup_latitude'], data['pickup_longitude'],
                            data['dropoff_latitude'], data['dropoff_longitude'])
        return data


def author_cleaning(df: pd.DataFrame) -> pd.DataFrame:
    """Cell 7 on the training rows, fare included."""
    df = df.dropna(how='any', axis='rows')
    mask = df['pickup_longitude'].between(-75, -73)
    mask &= df['dropoff_longitude'].between(-75, -73)
    mask &= df['pickup_latitude'].between(40, 42)
    mask &= df['dropoff_latitude'].between(40, 42)
    mask &= df['passenger_count'].between(0, 8)
    mask &= df['fare_amount'].between(0, 250)
    return df[mask]


class CleanedQuarterOutFit(RegressorMixin, BaseEstimator):
    """Cells 7 and 15: the author's cleaning, a quarter set aside, the model on the rest."""

    def __init__(self, model: Any = None, test_size: float = 0.25, random_state: int = 0) -> None:
        self.model = model
        self.test_size = test_size
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "CleanedQuarterOutFit":
        df = author_cleaning(X.assign(fare_amount=np.asarray(y, dtype=float)))
        X_train, _, y_train, _ = train_test_split(df.drop('fare_amount', axis=1), df['fare_amount'],
                                                  test_size=self.test_size, random_state=self.random_state)
        self.model_ = clone(self.model).fit(X_train, y_train.to_numpy())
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
    model = XGBRegressor(max_depth=12, gamma=0.001, min_child_weight=8.740952582296343,
                         max_delta_step=10.0, subsample=0.4, colsample_bytree=1.0,
                         n_estimators=250, n_jobs=N_JOBS)
    return Pipeline([("features", AuthorFeatures()), ("model", CleanedQuarterOutFit(model))])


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
