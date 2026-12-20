"""CES adapter: Kaggle kernel namakaho/nyctaxi (E70, queue order 541).

new-york-city-taxi-fare-prediction: the fare of a taxi ride. The notebook's LightGBM
re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell numbers are
those of nyctaxi.ipynb.

  rows     — training rows the author drops (`training_rows`): any missing value
             (cell 11), pickup and dropoff outside longitude (-75, -72) and latitude
             (39, 43) (cell 18), fare_amount <= 0.01 and distance <= 0.01 km (cell 24).
             Training part only; the author's test rows are all predicted (cells 42–51).
  features — cells 13, 14, 20, 21, 28 and 45, kept as written: month, year, weekday and
             hour of pickup_datetime; key, pickup_datetime and passenger_count dropped;
             distance[km] by the author's haversine called row by row with longitude
             passed as latitude (cell 21 takes iloc columns 1–4 of the training table,
             cell 45 columns 0–3 of the test table, both pickup_longitude,
             pickup_latitude, dropoff_longitude, dropoff_latitude, in the order
             sphere_dist(lat, lon, lat, lon)); the sum of haversine distances from pickup
             and to dropoff for JFK, EWR, LGA, the Statue of Liberty and NYC centre
             (cell 20, coordinates typed in by the author); `raised` = 1 after August
             2012 (cell 28). Column order of cell 49.
  scale    — MinMaxScaler fitted on the kept training rows (cell 37).
  model    — lgbm.train with the author's params (cell 38): gbdt, regression, rmse,
             31 leaves, lr 0.03, max_bin 5000, min_split_gain 0.5, min_child_samples 10,
             colsample_bytree 0.6, subsample 0.8 with bagging_fraction 1 and
             bagging_freq 20, zero_as_missing, num_rounds 50000 (which overrides
             num_boost_round=500), early stopping after 500 rounds on rmse of a 30 %
             split with random_state 42 of the kept rows; the model is trained on the
             other 70 %. The author's seed 0 is replaced by the run seed; nthread 4 by
             CES_N_JOBS. predict uses the best iteration, as Booster.predict does after
             early stopping (cell 51).

Not carried over: the 5000-row read for plots (cell 2), missing-value tables and
correlations printed (cells 9–11, 14, 32), maps and plots (cells 16–17, 22, 25, 27,
29–30, 33, 40, 48), the submission file (cell 51). The author reads the first 5 000 000
rows of the Kaggle train (cell 2); our training part has 80 000 rows, so the cap takes
all of them.

Behaviour on today's libraries (20.10/7), as the E71 check gives the original:
LightGBM 4 takes early stopping and logging as callbacks and has no `silent`;
pandas 2+ has no `.ix` (cell 49 selects columns by label). The adapter adds
deterministic and force_col_wise (the layout LightGBM picks itself here) and silences the
log: without them two runs of one seed differed in the last bit of a leaf value, which
moved the one holdout row with a missing dropoff. The original runs as written.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
RMSE on the fare, predictions the fares themselves.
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
from sklearn.preprocessing import MinMaxScaler

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "namakaho/nyctaxi"
COMPETITION = "new-york-city-taxi-fare-prediction"
TASK = "regression"
TARGET = "fare_amount"
METRIC = "rmse"
MSS_COLUMNS = ("pickup_datetime", "dropoff_longitude", "dropoff_latitude")  # 20.10/4
# The LightGBM settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("num_leaves", "min_child_samples")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

COLUMNS = ['pickup_longitude', 'pickup_latitude', 'dropoff_longitude', 'dropoff_latitude',
           'pickup_datetime_month', 'pickup_datetime_year', 'pickup_datetime_day_of_week',
           'pickup_datetime_day_of_hour', 'distance[km]', 'jfk_dist', 'ewr_dist', 'lga_dist',
           'sol_dist', 'nyc_dist', 'raised']
PARAMS = {
    'boosting_type': 'gbdt', 'objective': 'regression', 'nthread': 4, 'num_leaves': 31,
    'learning_rate': 0.03, 'max_depth': -1, 'subsample': 0.8, 'bagging_fraction': 1,
    'max_bin': 5000, 'bagging_freq': 20, 'colsample_bytree': 0.6, 'metric': 'rmse',
    'min_split_gain': 0.5, 'min_child_weight': 1, 'min_child_samples': 10,
    'scale_pos_weight': 1, 'zero_as_missing': True, 'seed': 0, 'num_rounds': 50000,
}


def sphere_dist(pickup_lat: Any, pickup_lon: Any, dropoff_lat: Any, dropoff_lon: Any) -> Any:
    R_earth = 6371
    pickup_lat, pickup_lon, dropoff_lat, dropoff_lon = map(
        np.radians, [pickup_lat, pickup_lon, dropoff_lat, dropoff_lon])
    dlat = dropoff_lat - pickup_lat
    dlon = dropoff_lon - pickup_lon
    a = np.sin(dlat / 2.0)**2 + np.cos(pickup_lat) * np.cos(dropoff_lat) * np.sin(dlon / 2.0)**2
    return 2 * R_earth * np.arcsin(np.sqrt(a))


def add_airport_dist(dataset: pd.DataFrame) -> pd.DataFrame:
    jfk_coord = (40.639722, -73.778889)
    ewr_coord = (40.6925, -74.168611)
    lga_coord = (40.77725, -73.872611)
    sol_coord = (40.6892, -74.0445)
    nyc_coord = (40.7141667, -74.0063889)
    pickup_lat = dataset['pickup_latitude']
    dropoff_lat = dataset['dropoff_latitude']
    pickup_lon = dataset['pickup_longitude']
    dropoff_lon = dataset['dropoff_longitude']
    for name, coord in (('jfk', jfk_coord), ('ewr', ewr_coord), ('lga', lga_coord),
                        ('sol', sol_coord), ('nyc', nyc_coord)):
        pickup = sphere_dist(pickup_lat, pickup_lon, coord[0], coord[1])
        dropoff = sphere_dist(coord[0], coord[1], dropoff_lat, dropoff_lon)
        dataset[name + '_dist'] = pickup + dropoff
    return dataset


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 13, 14, 20, 21, 28 (training) and 45, 49 (test): row-wise, nothing fitted."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        df['pickup_datetime'] = pd.to_datetime(df['pickup_datetime'])
        df['pickup_datetime_month'] = df['pickup_datetime'].dt.month
        df['pickup_datetime_year'] = df['pickup_datetime'].dt.year
        df['pickup_datetime_day_of_week'] = df['pickup_datetime'].dt.weekday
        df['pickup_datetime_day_of_hour'] = df['pickup_datetime'].dt.hour
        df = df.drop(['passenger_count', 'pickup_datetime', 'key'], axis=1)
        coords = df[['pickup_longitude', 'pickup_latitude', 'dropoff_longitude',
                     'dropoff_latitude']]
        df['distance[km]'] = [sphere_dist(coords.iloc[i, 0], coords.iloc[i, 1],
                                          coords.iloc[i, 2], coords.iloc[i, 3])
                              for i in range(0, len(coords))]
        add_airport_dist(df)
        df['raised'] = 0
        df.loc[df['pickup_datetime_year'] > 2012, 'raised'] = 1
        df.loc[(df['pickup_datetime_month'] > 8) & (df['pickup_datetime_year'] == 2012),
               'raised'] = 1
        return df.loc[:, COLUMNS]


def training_rows(frame: pd.DataFrame, features: pd.DataFrame) -> np.ndarray:
    """Cells 11, 18 and 24: the training rows the author keeps."""
    keep = frame.notna().all(axis=1).to_numpy().copy()
    for side in ('pickup', 'dropoff'):
        lon, lat = features[side + '_longitude'], features[side + '_latitude']
        keep &= ((lon > -75) & (lon < -72) & (lat > 39) & (lat < 43)).to_numpy()
    keep &= (frame[TARGET] > 0.01).to_numpy()
    keep &= (features['distance[km]'] > 0.01).to_numpy()
    return keep


class EarlyStoppedLightGBM(RegressorMixin, BaseEstimator):
    """Cell 38: lgbm.train stopping on a 30 % split (random_state 42) of the rows given."""

    def __init__(self, params: dict[str, Any] | None = None, stopping_rounds: int = 500,
                 valid_seed: int = 42, random_state: int = 0, num_leaves: int = 31,
                 min_child_samples: int = 10) -> None:
        self.params = params
        self.stopping_rounds = stopping_rounds
        self.valid_seed = valid_seed
        self.random_state = random_state
        self.num_leaves = num_leaves
        self.min_child_samples = min_child_samples

    def fit(self, X: Any, y: Any) -> "EarlyStoppedLightGBM":
        x_train, x_test, y_train, y_test = train_test_split(
            X, y, random_state=self.valid_seed, test_size=0.30)
        # On several threads a leaf's gradient sum is reduced in thread order: two runs of
        # one seed differed in the last bit of a leaf value. deterministic fixes the order;
        # col-wise is what LightGBM picks itself here.
        params = {**(self.params or {}), 'seed': self.random_state, 'nthread': N_JOBS,
                  'verbose': -1, 'deterministic': True, 'force_col_wise': True,
                  'num_leaves': self.num_leaves, 'min_child_samples': self.min_child_samples}
        train_set = lgbm.Dataset(x_train, y_train)
        valid_set = lgbm.Dataset(x_test, y_test)
        self.booster_ = lgbm.train(
            params, train_set=train_set, num_boost_round=500, valid_sets=valid_set,
            callbacks=[lgbm.early_stopping(self.stopping_rounds, verbose=False)])
        return self

    def predict(self, X: Any) -> np.ndarray:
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
    return Pipeline([("features", AuthorFeatures()), ("scale", MinMaxScaler()),
                     ("model", EarlyStoppedLightGBM(dict(PARAMS)))])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = pipeline.named_steps["features"]
    keep = training_rows(train, features.fit_transform(train.drop(columns=[TARGET])))
    kept = train.loc[keep]
    pipeline.fit(kept.drop(columns=[TARGET]), kept[TARGET])
    predicted = pipeline.predict(held.drop(columns=[TARGET]))
    metric = float(np.sqrt(mean_squared_error(held[TARGET], predicted)))
    return RunResult(metric, held.index.to_numpy(), predicted)
