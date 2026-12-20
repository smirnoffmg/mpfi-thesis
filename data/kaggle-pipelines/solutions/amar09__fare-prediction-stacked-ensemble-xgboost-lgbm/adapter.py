"""CES adapter: Kaggle kernel amar09/fare-prediction-stacked-ensemble-xgboost-lgbm (E70, 04.11.2026).

new-york-city-taxi-fare-prediction: the fare of a taxi ride. The notebook's submitted
model re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell
numbers are those of fare-prediction-stacked-ensemble-xgboost-lgbm.ipynb.

  features — `key` dropped (cell 15); in the training table only, passenger_count cast
             to uint8 and the four coordinates to float32 (cells 19–20; the test table
             keeps float64, so its distances are float64 and the training ones float32);
             pickup_datetime parsed (cell 28); hour, day, month, year, day_of_week
             (cell 31); `distance` by the author's haversine, which converts the latitudes
             to radians twice inside the cosines (cells 45–46); distances of pickup and
             dropoff from JFK, EWR and LGA at the author's hand-typed coordinates
             (cell 54); the 14 predictors of cell 76, passenger_count passed on for the
             row filter. `fit_transform` is the training path, `transform` the test path.
  model    — training rows only (FilteredLogTarget): rows with a gap dropped (cell 26);
             rows whose four coordinates lie outside the test table's min–max of each
             coordinate (cell 35 — the bounds come from the holdout's features, set in
             `run`); fare strictly between 0 and 350 (cell 39); passenger_count strictly
             between 0 and 8 (cell 42); target float32 (cell 20), then log1p (cell 73);
             1/20 of the rows set aside by an unseeded train_test_split (cell 76), here
             seeded with the model seed (01.11 a); LGBMRegressor(objective='regression',
             num_leaves=35, n_estimators=300) on the rest (cell 89), LightGBM's default
             seed replaced by the run seed; prediction expm1 of the model (cell 96).

What the code submits (21.10/1): the notebook writes xgb_submission.csv (cell 95),
lgbm_submission.csv (cell 96) and last ensembled_submission.csv (cell 98). Cell 98
computes the 0.5/0.5 blend but writes the `submission` frame of cell 96 unchanged, so
the last submission holds the LightGBM predictions; the LightGBM model is carried over,
although the title names the stacked ensemble.

Not carried over: memory reports, describe, plots and EDA (cells 7–13, 16, 21, 25, 29,
33, 36, 38, 41, 48–52, 57–73 except the log1p, 87); the random forest (cell 78) and the
XGBoost model (cells 86, 95) and the blend printed on the split (cell 92), none of which
reaches the last submission; the commented-out grid search and forest submission (cells
82, 84, 97); the submission files. `nrows=2_000_000` (cell 5) reads more rows than our
training part has.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), RMSE of
the fare (the competition's metric); predictions are fares of every holdout row.
"""

import os
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "amar09/fare-prediction-stacked-ensemble-xgboost-lgbm"
COMPETITION = "new-york-city-taxi-fare-prediction"
TASK = "regression"
TARGET = "fare_amount"
METRIC = "rmse"
MSS_COLUMNS = ("pickup_datetime", "dropoff_longitude", "dropoff_latitude")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

COORDS = ["pickup_longitude", "pickup_latitude", "dropoff_longitude", "dropoff_latitude"]
SELECTED_PREDICTORS = [
    'pickup_longitude', 'pickup_latitude', 'dropoff_longitude', 'dropoff_latitude',
    'pickup_jfk_distance', 'dropof_jfk_distance', 'pickup_ewr_distance', 'dropof_ewr_distance',
    'pickup_lga_distance', 'dropof_lga_distance', 'hour', 'month', 'year', 'distance',
]
# The training table's other columns, checked for gaps by cell 26's dropna.
RAW = [*COORDS, "passenger_count", "hour"]


def degree_to_radion(degree: Any) -> Any:
    return degree * (np.pi / 180)


def calculate_distance(pickup_latitude: Any, pickup_longitude: Any,
                       dropoff_latitude: Any, dropoff_longitude: Any) -> Any:
    from_lat = degree_to_radion(pickup_latitude)
    from_long = degree_to_radion(pickup_longitude)
    to_lat = degree_to_radion(dropoff_latitude)
    to_long = degree_to_radion(dropoff_longitude)
    radius = 6371.01
    lat_diff = to_lat - from_lat
    long_diff = to_long - from_long
    a = np.sin(lat_diff / 2)**2 + np.cos(degree_to_radion(from_lat)) * np.cos(degree_to_radion(to_lat)) * np.sin(long_diff / 2)**2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    return radius * c


def add_distances_from_airport(dataset: pd.DataFrame) -> pd.DataFrame:
    jfk_coords = (40.639722, -73.778889)
    ewr_coords = (40.6925, -74.168611)
    lga_coords = (40.77725, -73.872611)
    dataset['pickup_jfk_distance'] = calculate_distance(jfk_coords[0], jfk_coords[1], dataset.pickup_latitude, dataset.pickup_longitude)
    dataset['dropof_jfk_distance'] = calculate_distance(jfk_coords[0], jfk_coords[1], dataset.dropoff_latitude, dataset.dropoff_longitude)
    dataset['pickup_ewr_distance'] = calculate_distance(ewr_coords[0], ewr_coords[1], dataset.pickup_latitude, dataset.pickup_longitude)
    dataset['dropof_ewr_distance'] = calculate_distance(ewr_coords[0], ewr_coords[1], dataset.dropoff_latitude, dataset.dropoff_longitude)
    dataset['pickup_lga_distance'] = calculate_distance(lga_coords[0], lga_coords[1], dataset.pickup_latitude, dataset.pickup_longitude)
    dataset['dropof_lga_distance'] = calculate_distance(lga_coords[0], lga_coords[1], dataset.dropoff_latitude, dataset.dropoff_longitude)
    return dataset


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 15–54: fit_transform takes the training table's path, transform the test's."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def fit_transform(self, X: pd.DataFrame, y: Any = None, **fit_params: Any) -> pd.DataFrame:
        X = X.copy()
        X["passenger_count"] = X["passenger_count"].astype(dtype='uint8')
        for column in COORDS:
            X[column] = X[column].astype(dtype='float32')
        return self.transform(X)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        dataset = X.drop(columns=["key"], errors="ignore").copy()
        dataset['pickup_datetime'] = pd.to_datetime(arg=dataset['pickup_datetime'])
        dataset['hour'] = dataset.pickup_datetime.dt.hour
        dataset['day'] = dataset.pickup_datetime.dt.day
        dataset['month'] = dataset.pickup_datetime.dt.month
        dataset['year'] = dataset.pickup_datetime.dt.year
        dataset['day_of_week'] = dataset.pickup_datetime.dt.dayofweek
        dataset['distance'] = calculate_distance(dataset.pickup_latitude, dataset.pickup_longitude,
                                                 dataset.dropoff_latitude, dataset.dropoff_longitude)
        dataset = add_distances_from_airport(dataset)
        return dataset.loc[:, [*SELECTED_PREDICTORS, "passenger_count"]]


class FilteredLogTarget(RegressorMixin, BaseEstimator):
    """Cells 26, 35, 39, 42, 73, 76, 89, 96: row filters, log1p target, a 19/20 fit."""

    def __init__(self, estimator: Any = None, bounds: dict[str, tuple[Any, Any]] | None = None,
                 test_size: float = 1 / 20, random_state: int = 0) -> None:
        self.estimator = estimator
        self.bounds = bounds
        self.test_size = test_size
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "FilteredLogTarget":
        train = X.copy()
        train.insert(0, TARGET, np.asarray(y).astype(dtype='float32'))
        train = train.dropna(subset=[TARGET, *RAW])
        for column, (low, high) in (self.bounds or {}).items():
            train = train[train[column].between(low, high)]
        train = train[train[TARGET].between(0, 350, inclusive="neither")]
        train = train[train.passenger_count.between(0, 8, inclusive="neither")]
        target = np.log1p(train[TARGET])
        features = train.loc[:, SELECTED_PREDICTORS].values
        X_train, _, y_train, _ = train_test_split(features, target.values, test_size=self.test_size,
                                                  random_state=self.random_state)
        self.estimator_ = clone(self.estimator).fit(X_train, y_train)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.expm1(self.estimator_.predict(X.loc[:, SELECTED_PREDICTORS].values))


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    model = lgb.LGBMRegressor(objective='regression', num_leaves=35, n_estimators=300,
                              n_jobs=N_JOBS, verbose=-1)
    return Pipeline([("features", AuthorFeatures()), ("model", FilteredLogTarget(model))])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    # Cell 35 bounds the training coordinates by the test table's own min and max.
    bounds = {c: (held[c].min(), held[c].max()) for c in COORDS}
    pipeline.set_params(model__bounds=bounds)
    pipeline.fit(train.drop(columns=[TARGET]), train[TARGET])
    predicted = pipeline.predict(held.drop(columns=[TARGET]))
    metric = float(np.sqrt(mean_squared_error(held[TARGET], predicted)))
    return RunResult(metric, held.index.to_numpy(), predicted)
