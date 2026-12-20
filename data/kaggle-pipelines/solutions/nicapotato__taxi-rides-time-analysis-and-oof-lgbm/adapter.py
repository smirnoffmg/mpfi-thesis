"""CES adapter: Kaggle kernel nicapotato/taxi-rides-time-analysis-and-oof-lgbm (E70).

new-york-city-taxi-fare-prediction: the fare of a taxi ride. The notebook's out-of-fold
LightGBM re-expressed as one scikit-learn estimator; the notebook is not executed. Cell
numbers are those of taxi-rides-time-analysis-and-oof-lgbm.ipynb.

  read     — cell 2: `key` as the index, not a feature; the training part loses rows with
             a missing value (`dropna`); nrows 6000000 is above our row count, a no-op.
  filter   — cell 6: training rows with fare in (0, 200], passenger_count in (0, 9],
             then clean_df of cell 4 (fare > 0, both points inside lon (-80, -70),
             lat (35, 45)); the holdout is not filtered.
  features — cell 4 functions, applied in cell 6: coordinate differences, straight
             distance and its sin/cos variants, the author's haversine (the sin² of the
             formula is written as sin, so it is NaN where a < 0; kept) and bearing;
             distances to the city centre and three airports; hour, ISO week, month,
             year, day of year, ISO week again, weekday, quarter, day of month from the
             pickup time, parsed with the strict format '%Y-%m-%d %H:%M:%S' after
             removing " UTC".
  target   — cell 6 time_agg: sum, mean, std, skew, 80th and 20th percentile of the
             TRAINING part's fare by passenger_count, weekday, quarter, month, year,
             hour, (weekday, month, year) and (hour, weekday, month, year), merged into
             training and holdout rows by left join (02.11 c: training target only).
             The two fare-per-distance ratios of cell 6 are training-only and dropped
             by cell 18, so they are not built here.
  model    — cells 18–20: the training columns put in the holdout's order, one
             lgb.Dataset over all training rows (bins found once on all of them), five
             folds of KFold(shuffle, random_state 1); per fold lgb.train with the
             author's params (gbdt, regression, metric rmse, library defaults
             otherwise), up to 3500 rounds, early stopping after 125 on the fold's
             validation rows; the holdout prediction is the running sum of each fold's
             prediction / 5 (cell 21 writes it as the submission).

Not carried over: the timing, percentage and time-range prints (cells 2, 6, 8), the
plots (cells 10–16), the out-of-fold predictions and their printed RMSE (cell 20: they
feed nothing into the submission), the submission file (cell 21).

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
pandas 2 removed `Series.dt.week` and `.dt.weekofyear`; both are the ISO week, now
`.dt.isocalendar().week` (patches.md). LightGBM 4 takes early stopping as a callback.
The author sets no seed: LightGBM's default seeds are replaced by the run seed; without
bagging or feature sampling and with fewer rows than bin_construct_sample_cnt it changes
nothing (e71.note). The adapter adds deterministic and force_row_wise (the histogram mode
LightGBM picks here on its own), as the accepted shivamb adapter adds deterministic: on 4
threads without them a leaf value moved by one ulp between two fits of one seed.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), RMSE of
the fare, as the competition scores it.
"""

import os
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "nicapotato/taxi-rides-time-analysis-and-oof-lgbm"
COMPETITION = "new-york-city-taxi-fare-prediction"
TASK = "regression"
TARGET = "fare_amount"
METRIC = "rmse"
MSS_COLUMNS = ("pickup_datetime", "dropoff_longitude", "dropoff_latitude")  # 20.10/4
# The LightGBM settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("num_leaves", "min_child_samples")
SPLIT_SEED = kaggle.SPLIT_SEED
KEY = "key"

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

LGBM_PARAMS = {'task': 'train', 'boosting_type': 'gbdt', 'objective': 'regression', 'metric': 'rmse'}
VARS_TO_AGG = ["passenger_count", "weekday", "quarter", "month", "year", "hour_of_day",
               ["weekday", "month", "year"], ["hour_of_day", "weekday", "month", "year"]]
TRAIN_ONLY = ("fare_amount", "pickup_datetime")


def prepare_distance_features(df: pd.DataFrame) -> pd.DataFrame:
    df['longitude_distance'] = abs(df['pickup_longitude'] - df['dropoff_longitude'])
    df['latitude_distance'] = abs(df['pickup_latitude'] - df['dropoff_latitude'])
    df['distance_travelled'] = (df['longitude_distance'] ** 2 + df['latitude_distance'] ** 2) ** .5
    df['distance_travelled_sin'] = np.sin((df['longitude_distance'] ** 2 * df['latitude_distance'] ** 2) ** .5)
    df['distance_travelled_cos'] = np.cos((df['longitude_distance'] ** 2 * df['latitude_distance'] ** 2) ** .5)
    df['distance_travelled_sin_sqrd'] = np.sin((df['longitude_distance'] ** 2 * df['latitude_distance'] ** 2) ** .5) ** 2
    df['distance_travelled_cos_sqrd'] = np.cos((df['longitude_distance'] ** 2 * df['latitude_distance'] ** 2) ** .5) ** 2
    R = 6371e3
    phi1 = np.radians(df['pickup_latitude'])
    phi2 = np.radians(df['dropoff_latitude'])
    phi_chg = np.radians(df['pickup_latitude'] - df['dropoff_latitude'])
    delta_chg = np.radians(df['pickup_longitude'] - df['dropoff_longitude'])
    a = np.sin(phi_chg / 2) + np.cos(phi1) * np.cos(phi2) * np.sin(delta_chg / 2)
    c = 2 * np.arctan2(a ** .5, (1 - a) ** .5)
    df['haversine'] = R * c
    y = np.sin(delta_chg * np.cos(phi2))
    x = np.cos(phi1) * np.sin(phi2) - np.sin(phi1) * np.cos(phi2) * np.cos(delta_chg)
    df['bearing'] = np.arctan2(y, x)
    return df


def prepare_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df['pickup_datetime'] = df['pickup_datetime'].str.replace(" UTC", "")
    df['pickup_datetime'] = pd.to_datetime(df['pickup_datetime'], format='%Y-%m-%d %H:%M:%S')
    df['hour_of_day'] = df.pickup_datetime.dt.hour
    df['week'] = df.pickup_datetime.dt.isocalendar().week
    df['month'] = df.pickup_datetime.dt.month
    df["year"] = df.pickup_datetime.dt.year
    df['day_of_year'] = df.pickup_datetime.dt.dayofyear
    df['week_of_year'] = df.pickup_datetime.dt.isocalendar().week
    df["weekday"] = df.pickup_datetime.dt.weekday
    df["quarter"] = df.pickup_datetime.dt.quarter
    df["day_of_month"] = df.pickup_datetime.dt.day
    return df


def dist(pickup_lat: Any, pickup_long: Any, dropoff_lat: Any, dropoff_long: Any) -> Any:
    return np.abs(dropoff_lat - pickup_lat) + np.abs(dropoff_long - pickup_long)


def airport_feats(data: pd.DataFrame) -> pd.DataFrame:
    nyc = (-74.0063889, 40.7141667)
    jfk = (-73.7822222222, 40.6441666667)
    ewr = (-74.175, 40.69)
    lgr = (-73.87, 40.77)
    data['distance_to_center'] = dist(nyc[1], nyc[0], data['pickup_latitude'], data['pickup_longitude'])
    data['pickup_distance_to_jfk'] = dist(jfk[1], jfk[0], data['pickup_latitude'], data['pickup_longitude'])
    data['dropoff_distance_to_jfk'] = dist(jfk[1], jfk[0], data['dropoff_latitude'], data['dropoff_longitude'])
    data['pickup_distance_to_ewr'] = dist(ewr[1], ewr[0], data['pickup_latitude'], data['pickup_longitude'])
    data['dropoff_distance_to_ewr'] = dist(ewr[1], ewr[0], data['dropoff_latitude'], data['dropoff_longitude'])
    data['pickup_distance_to_lgr'] = dist(lgr[1], lgr[0], data['pickup_latitude'], data['pickup_longitude'])
    data['dropoff_distance_to_lgr'] = dist(lgr[1], lgr[0], data['dropoff_latitude'], data['dropoff_longitude'])
    return data


def percentile(n: int) -> Any:
    def percentile_(x: Any) -> Any:
        return np.percentile(x, n)
    percentile_.__name__ = 'percentile_%s' % n
    return percentile_


def fare_aggregates(train: pd.DataFrame) -> list[tuple[Any, pd.DataFrame]]:
    tables = []
    for var in VARS_TO_AGG:
        agg = train.groupby(var)["fare_amount"].agg(["sum", "mean", "std", "skew", percentile(80), percentile(20)])
        if isinstance(var, list):
            agg.columns = pd.Index(["fare_by_" + "_".join(var) + "_" + str(e) for e in agg.columns.tolist()])
        else:
            agg.columns = pd.Index(["fare_by_" + var + "_" + str(e) for e in agg.columns.tolist()])
        tables.append((var, agg))
    return tables


def merge_aggregates(df: pd.DataFrame, tables: list[tuple[Any, pd.DataFrame]]) -> pd.DataFrame:
    for var, agg in tables:
        df = pd.merge(df, agg, on=var, how="left")
    return df


def clean_df(df: pd.DataFrame) -> pd.DataFrame:
    return df[(df.fare_amount > 0) &
              (df.pickup_longitude > -80) & (df.pickup_longitude < -70) &
              (df.pickup_latitude > 35) & (df.pickup_latitude < 45) &
              (df.dropoff_longitude > -80) & (df.dropoff_longitude < -70) &
              (df.dropoff_latitude > 35) & (df.dropoff_latitude < 45)]


def holdout_features(X: pd.DataFrame, tables: list[tuple[Any, pd.DataFrame]]) -> pd.DataFrame:
    test_df = X.drop(columns=[KEY], errors="ignore").copy()
    test_df = airport_feats(prepare_distance_features(test_df))
    test_df = prepare_time_features(test_df)
    test_df = merge_aggregates(test_df, tables)
    return test_df.drop("pickup_datetime", axis=1)


class OutOfFoldLightGBM(RegressorMixin, BaseEstimator):
    """Cells 2–21: the author's cleaning, features, fare aggregates and five fold boosters."""

    def __init__(self, n_splits: int = 5, fold_seed: int = 1, num_boost_round: int = 3500,
                 stopping_rounds: int = 125, num_leaves: int = 31, min_child_samples: int = 20,
                 random_state: int = 0) -> None:
        self.n_splits = n_splits
        self.fold_seed = fold_seed
        self.num_boost_round = num_boost_round
        self.stopping_rounds = stopping_rounds
        self.num_leaves = num_leaves
        self.min_child_samples = min_child_samples
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "OutOfFoldLightGBM":
        train = X.drop(columns=[KEY], errors="ignore").copy()
        train.insert(0, "fare_amount", np.asarray(y, dtype=float))
        train = train.dropna()
        train = train.loc[(train["fare_amount"] > 0) & (train["fare_amount"] <= 200), :]
        train = train.loc[(train["passenger_count"] > 0) & (train["passenger_count"] <= 9), :]
        train = clean_df(train)
        train = airport_feats(prepare_distance_features(train))
        train = prepare_time_features(train)
        self.tables_ = fare_aggregates(train)
        train = merge_aggregates(train, self.tables_)
        self.columns_ = [c for c in train.columns if c not in TRAIN_ONLY]
        target = train.fare_amount.copy()
        train = train[self.columns_]
        dtrain = lgb.Dataset(train, label=target, free_raw_data=False)
        # deterministic and the row-wise histograms LightGBM picks here anyway: on 4 threads
        # without them a leaf value moves by one ulp between two runs of one seed.
        params = {**LGBM_PARAMS, "num_threads": N_JOBS, "seed": self.random_state,
                  "deterministic": True, "force_row_wise": True,
                  "num_leaves": self.num_leaves, "min_child_samples": self.min_child_samples}
        folds = KFold(n_splits=self.n_splits, shuffle=True, random_state=self.fold_seed)
        dtrain.construct()
        self.boosters_ = []
        for trn_idx, val_idx in folds.split(train):
            self.boosters_.append(lgb.train(
                params=params,
                train_set=dtrain.subset(trn_idx),
                valid_sets=dtrain.subset(val_idx),
                num_boost_round=self.num_boost_round,
                callbacks=[lgb.early_stopping(self.stopping_rounds, verbose=False)],
            ))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        test_df = holdout_features(X, self.tables_)
        if list(test_df.columns) != self.columns_:
            raise ValueError("holdout columns differ from the training columns")
        fold_preds = np.zeros(len(test_df))
        for booster in self.boosters_:
            fold_preds += booster.predict(test_df) / self.n_splits
        return fold_preds


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("model", OutOfFoldLightGBM())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    predicted = pipeline.predict(features.loc[test])
    metric = float(np.sqrt(mean_squared_error(frame.loc[test, TARGET], predicted)))
    return RunResult(metric, frame.index[test].to_numpy(), predicted)
