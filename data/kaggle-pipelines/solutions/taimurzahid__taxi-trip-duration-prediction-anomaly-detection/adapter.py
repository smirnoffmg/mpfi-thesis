"""CES adapter: Kaggle kernel taimurzahid/taxi-trip-duration-prediction-anomaly-detection (E70, 05.11.2026).

nyc-taxi-trip-duration: the duration of a taxi trip in seconds. The notebook's model
re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell numbers are
those of taxi-trip-duration-prediction-anomaly-detection.ipynb.

  distance — geodesic distance in miles between pickup and dropoff (geopy, cells 11–13),
             row by row on every part.
  model    — on the training rows: IsolationForest (contamination 0.01) over distance and
             trip_duration, rows it calls anomalous dropped (cells 23, 26); KMeans with 5
             clusters on pickup and on dropoff coordinates of the kept rows, each part
             labelled by them (cells 45–50); one-hot columns of the two cluster labels,
             store_and_fwd_flag, passenger_count and vendor_id (cells 55–60); the model
             matrix is distance and those columns (cell 66). XGBRegressor with the
             library's defaults on trip_duration (cells 67–68). The holdout gets the
             three columns of cell 65 set to 0, whatever its own values, and the
             author's typed column list of cell 72; predictions are raw seconds (cell 73).

Repair on our part (02.11 e, the same in the original, patches.md): the author's column
list (cell 72) names one-hot columns of every passenger count 0–9; a part without some
count lacks the column and the selection raises KeyError, and the training matrix has
fewer columns than the test matrix. Both matrices are reindexed to the author's list,
a missing column filled with 0 (the value cell 65 types in for the columns missing from
Kaggle's test).

Not carried over: listing, head/info cells (3, 7–9, 24, 43–44, 62–64, 70–71, 74), plots
(15–20, 22, 25, 32–33, 36, 40), the datetime and date columns (28–31; nothing of them
reaches the model, and cell 29 copies train's dates into test), the two Prophet
forecasts (35–41; they feed nothing into the submission), the backups (52–53), the
submission file (75–76).

Seeds: the author fixes random_state 42 on the IsolationForest and both KMeans and
leaves XGBRegressor on its default seed (0); here all three take the run's model seed.
With the defaults (no subsampling) the booster's seed changes nothing. n_estimators 100
and max_depth 6 are xgboost 3.4.1's defaults (read from the booster's config), named so
that PPS can move them. Today's libraries
(20.10/7): KMeans with n_init 'auto' (scikit-learn 1.4+), xgboost 3 hist trees; the
one-hot columns are bool and `.values` gives an object matrix, as in the original.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric RMSLE
(the competition's) with negative predictions clipped to 0, as tools/compare.py scores
them; predictions are seconds.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from geopy.distance import geodesic
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.metrics import mean_squared_log_error
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "taimurzahid/taxi-trip-duration-prediction-anomaly-detection"
COMPETITION = "nyc-taxi-trip-duration"
TASK = "regression"
TARGET = "trip_duration"
METRIC = "rmsle"
MSS_COLUMNS = ("pickup_longitude", "dropoff_latitude", "pickup_latitude")  # 20.10/4
MODEL_PARAMS = ("n_estimators", "max_depth")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

ONE_HOT = (("pickup_clusters", "pickup_cluster"), ("dropoff_clusters", "dropoff_cluster"),
           ("store_and_fwd_flag", "store_and_fwd_flag"), ("passenger_count", "passenger_count"),
           ("vendor_id", "vendor_id"))
TEST_ZEROS = ("dropoff_cluster_4", "passenger_count_7", "passenger_count_8")
COLUMNS = ['distance', 'pickup_cluster_0', 'pickup_cluster_1', 'pickup_cluster_2',
           'pickup_cluster_3', 'pickup_cluster_4', 'dropoff_cluster_0',
           'dropoff_cluster_1', 'dropoff_cluster_2', 'dropoff_cluster_3',
           'dropoff_cluster_4', 'store_and_fwd_flag_N', 'store_and_fwd_flag_Y',
           'passenger_count_0', 'passenger_count_1', 'passenger_count_2',
           'passenger_count_3', 'passenger_count_4', 'passenger_count_5',
           'passenger_count_6', 'passenger_count_7', 'passenger_count_8',
           'passenger_count_9', 'vendor_id_1', 'vendor_id_2']


def get_distance(source_lat: float, source_long: float, dest_lat: float, dest_long: float) -> float:
    return float(geodesic((source_lat, source_long), (dest_lat, dest_long)).miles)


class GeodesicDistance(BaseEstimator, TransformerMixin):
    """Cells 12–13."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "GeodesicDistance":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        X['distance'] = X.apply(lambda x: get_distance(x.pickup_latitude, x.pickup_longitude,
                                                       x.dropoff_latitude, x.dropoff_longitude), axis=1)
        return X


def _one_hot(df: pd.DataFrame) -> pd.DataFrame:
    """Cells 55–60 and the selection of cells 66/69: distance and the one-hot columns."""
    out = df[['distance']]
    for column, prefix in ONE_HOT:
        out = out.join(pd.get_dummies(df[column], prefix=prefix))
    return out


class AnomalyFilteredXGB(RegressorMixin, BaseEstimator):
    """Cells 23–26, 45–50, 55–68 on the training rows; 46, 48, 50, 56–60, 65, 69–73 on new rows."""

    def __init__(self, contamination: float = 0.01, n_clusters: int = 5,
                 n_estimators: int = 100, max_depth: int = 6,
                 random_state: int = 0) -> None:
        self.contamination = contamination
        self.n_clusters = n_clusters
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "AnomalyFilteredXGB":
        train = X.copy()
        train['trip_duration'] = np.asarray(y)
        clf = IsolationForest(random_state=self.random_state, contamination=self.contamination)
        train['Anomaly'] = clf.fit_predict(train[['distance', 'trip_duration']])
        train = train.loc[train['Anomaly'] == 1].copy()
        self.pickup_ = KMeans(n_clusters=self.n_clusters, random_state=self.random_state).fit(
            train[['pickup_longitude', 'pickup_latitude']])
        pickup_clusters = self.pickup_.predict(train[['pickup_longitude', 'pickup_latitude']])
        self.dropoff_ = KMeans(n_clusters=self.n_clusters, random_state=self.random_state).fit(
            train[['dropoff_longitude', 'dropoff_latitude']])
        dropoff_clusters = self.dropoff_.predict(train[['dropoff_longitude', 'dropoff_latitude']])
        train['pickup_clusters'] = pickup_clusters
        train['dropoff_clusters'] = dropoff_clusters
        matrix = _one_hot(train).reindex(columns=COLUMNS, fill_value=0)
        self.model_ = XGBRegressor(n_estimators=self.n_estimators, max_depth=self.max_depth,
                                   random_state=self.random_state, n_jobs=N_JOBS)
        self.model_.fit(matrix.values, train['trip_duration'].values)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        test = X.copy()
        test['pickup_clusters'] = self.pickup_.predict(test[['pickup_longitude', 'pickup_latitude']])
        test['dropoff_clusters'] = self.dropoff_.predict(test[['dropoff_longitude', 'dropoff_latitude']])
        matrix = _one_hot(test)
        for column in TEST_ZEROS:
            matrix[column] = 0
        matrix = matrix.reindex(columns=COLUMNS, fill_value=0)
        return np.asarray(self.model_.predict(matrix.values))


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("distance", GeodesicDistance()), ("model", AnomalyFilteredXGB())])


def rmsle(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_log_error(y, np.clip(p, 0, None))))


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    predicted = pipeline.predict(features.loc[test])
    metric = rmsle(frame.loc[test, TARGET].to_numpy(), predicted)
    return RunResult(metric, frame.index[test].to_numpy(), predicted)
