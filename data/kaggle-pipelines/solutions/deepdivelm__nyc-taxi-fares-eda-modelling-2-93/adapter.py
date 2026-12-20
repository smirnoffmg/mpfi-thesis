"""CES adapter: Kaggle kernel deepdivelm/nyc-taxi-fares-eda-modelling-2-93 (E70, 05.11.2026).

new-york-city-taxi-fare-prediction: the fare of a taxi trip, scored by RMSE. The
notebook's submitted model — a weighted average of LightGBM (94 % in the author's run)
and k nearest neighbours (cell 0, cells 61–71) — re-expressed as a scikit-learn
Pipeline; the notebook is not executed. Cell numbers are those of the .ipynb.

  clean    — cell 10 `clean_df` on the training part, as `load_df` calls it (one chunk:
             the part is below 5 million rows): pickup time cut to 15 characters
             ("YYYY-MM-DD HH:M", so the minute keeps its tens digit only — kept) and
             parsed; longitude and latitude swapped back where dropoff latitude <
             dropoff longitude; rows with a gap dropped; kept are 0 < fare ≤ 500,
             0 < passengers ≤ 6, longitudes in [-75, -72], latitudes in [40, 42].
             The holdout is only cut and parsed (cell 62), as the author's test.
  features — cells 25 and 61 `shared_features` + `modelling_features`: year, geodesic
             distance and bearing (pyproj WGS84), distances of pickup and dropoff to six
             fixed points (NYC centre, JFK, LaGuardia, Newark, the "chp" spot of long
             cheap trips found in cell 41, the "exp" area of high fare per km found in
             cell 56), sine and cosine of time of day, bearing, day of year and weekday,
             and the bearing cut into 37 equal bins (pd.cut on each part's own range);
             the raw time columns dropped. Stateless, applied to each part apart.
  model    — cell 62: training rows kept inside the holdout's coordinate range ± 0.1;
             cell 14 `get_split_sets`: 10 % validation split, random_state 0 (fixed by the
             author); cell 62: fare per km by bearing bin from the training split's target
             (distance > 5 m), adjusted distance = bin rate × distance / largest rate, on
             every part; cell 64: KNeighborsRegressor on the four coordinates, k from
             [18, 24, 30, 40] by validation RMSE; cell 65: LightGBM gbdt, regression,
             reg_sqrt, lr 0.03, 1200 leaves, max_bin 5000, up to 5000 rounds, stopping
             after 50 on validation RMSE; cell 69: the KNN weight from 0, 0.01, …, 1 by
             validation RMSE; cell 71: the blend at the best iteration.

Not carried over: pandas_profiling and every plot (cells 6, 8, 19, 28–58, 66), the EDA
frames and prints (cells 4, 12, 27, 33–41), the baseline models on raw columns (cells
15–23) and the linear regression of cell 63 — none feeds the submission; the submission
file (cell 71).

Behaviour on our holdout (02.11 e): the author's test had no gaps; one holdout row has
no dropoff coordinates, and the bearing-bin lookup of cell 62 fails on it (KeyError: nan).
The holdout's gaps are filled with 0, the raw data's own code for a missing location;
the original gets the same fill. The holdout is otherwise not cleaned, as the author's
test was not: 397 of 20 000 rows lie outside the author's coordinate box (swapped or
zero coordinates), so the range filter of cell 62 keeps every training row here.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
LightGBM 4 takes neither `silent` on Dataset nor `verbose_eval` on train; neither
changes the model.

Seeds: the validation split keeps the author's random_state 0. The author's LightGBM is
unseeded, so it runs on the library default seeds; the run seed replaces them. Without
bagging or feature fraction and with fewer rows than bin_construct_sample_cnt (200000),
no seed is used, so the seed changes nothing. KNN is deterministic.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
RMSE, predictions are the blended fares.

Data: the competition's training frame as check-data built it (E65, a 100 000-row
sample of train.csv), cached as <data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import lightgbm as lgbm
import numpy as np
import pandas as pd
from pyproj import Geod
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "deepdivelm/nyc-taxi-fares-eda-modelling-2-93"
COMPETITION = "new-york-city-taxi-fare-prediction"
TASK = "regression"
TARGET = "fare_amount"
METRIC = "rmse"
MSS_COLUMNS = ("pickup_datetime", "dropoff_longitude", "dropoff_latitude")  # 20.10/4
# The LightGBM settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("num_leaves", "learning_rate")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
FEATURES = ["pickup_datetime", "pickup_longitude", "pickup_latitude",
            "dropoff_longitude", "dropoff_latitude", "passenger_count"]
KNN_COLS = ['pickup_longitude', 'pickup_latitude', 'dropoff_longitude', 'dropoff_latitude']
K_CHOICES = [18, 24, 30, 40]
LGBM_PARAMS = {
    'objective': 'regression',
    'boosting': 'gbdt',
    'reg_sqrt': True,
    'max_depth': -1,
    'max_bin': 5000,
    'num_rounds': 5000,
    'early_stopping_round': 50,
    'metric': 'rmse'
}


def _parse_time(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['pickup_datetime'] = df['pickup_datetime'].str.slice(0, 15)
    df['pickup_datetime'] = pd.to_datetime(df['pickup_datetime'], utc=True, format='%Y-%m-%d %H:%M')
    return df


def clean_df(df: pd.DataFrame) -> pd.DataFrame:
    df = _parse_time(df)
    df = df.assign(rev=df.dropoff_latitude < df.dropoff_longitude)
    idx = (df['rev'] == 1)
    df.loc[idx, ['dropoff_longitude', 'dropoff_latitude']] = df.loc[idx, ['dropoff_latitude', 'dropoff_longitude']].values
    df.loc[idx, ['pickup_longitude', 'pickup_latitude']] = df.loc[idx, ['pickup_latitude', 'pickup_longitude']].values
    criteria = (
        " 0 < fare_amount <= 500"
        " and 0 < passenger_count <= 6 "
        " and -75 <= pickup_longitude <= -72 "
        " and -75 <= dropoff_longitude <= -72 "
        " and 40 <= pickup_latitude <= 42 "
        " and 40 <= dropoff_latitude <= 42 "
    )
    return df.dropna().query(criteria).reset_index().drop(columns=['rev', 'index'])


def distance(lon1: Any, lat1: Any, lon2: Any, lat2: Any) -> Any:
    az12, az21, dist = Geod(ellps='WGS84').inv(lon1, lat1, lon2, lat2)
    return dist


def direction(lon1: Any, lat1: Any, lon2: Any, lat2: Any) -> Any:
    az12, az21, dist = Geod(ellps='WGS84').inv(lon1, lat1, lon2, lat2)
    return az12


def shared_features(df: pd.DataFrame) -> pd.DataFrame:
    rows = len(df)
    nyc_long, nyc_lat = [-74.001541] * rows, [40.724944] * rows
    jfk_long, jfk_lat = [-73.785937] * rows, [40.645494] * rows
    lga_long, lga_lat = [-73.872067] * rows, [40.774071] * rows
    nla_long, nla_lat = [-74.177721] * rows, [40.690764] * rows
    chp_long, chp_lat = [-73.137393] * rows, [41.366138] * rows
    exp_long, exp_lat = [-74.0375] * rows, [40.736] * rows
    pickup_long = df.pickup_longitude.tolist()
    pickup_lat = df.pickup_latitude.tolist()
    dropoff_long = df.dropoff_longitude.tolist()
    dropoff_lat = df.dropoff_latitude.tolist()
    # pd.Series aligns on the index, as in the author's code: parts come with a range index.
    return df.assign(
        year=df.pickup_datetime.dt.year,
        dayofyear=df.pickup_datetime.dt.dayofyear,
        weekday=df.pickup_datetime.dt.dayofweek,
        time=(df.pickup_datetime.dt.hour + df.pickup_datetime.dt.minute / 5),
        distance=distance(pickup_long, pickup_lat, dropoff_long, dropoff_lat),
        direction=direction(pickup_long, pickup_lat, dropoff_long, dropoff_lat),
        pickup_dist_nyc=pd.Series(distance(pickup_long, pickup_lat, nyc_long, nyc_lat)),
        dropoff_dist_nyc=pd.Series(distance(dropoff_long, dropoff_lat, nyc_long, nyc_lat)),
        pickup_dist_jfk=pd.Series(distance(pickup_long, pickup_lat, jfk_long, jfk_lat)),
        dropoff_dist_jfk=pd.Series(distance(dropoff_long, dropoff_lat, jfk_long, jfk_lat)),
        pickup_dist_lga=pd.Series(distance(pickup_long, pickup_lat, lga_long, lga_lat)),
        dropoff_dist_lga=pd.Series(distance(dropoff_long, dropoff_lat, lga_long, lga_lat)),
        pickup_dist_nla=pd.Series(distance(pickup_long, pickup_lat, nla_long, nla_lat)),
        dropoff_dist_nla=pd.Series(distance(dropoff_long, dropoff_lat, nla_long, nla_lat)),
        pickup_dist_chp=pd.Series(distance(pickup_long, pickup_lat, chp_long, chp_lat)),
        dropoff_dist_chp=pd.Series(distance(dropoff_long, dropoff_lat, chp_long, chp_lat)),
        pickup_dist_exp=pd.Series(distance(pickup_long, pickup_lat, exp_long, exp_lat)),
        dropoff_dist_exp=pd.Series(distance(dropoff_long, dropoff_lat, exp_long, exp_lat))
    )


def modelling_features(df: pd.DataFrame) -> pd.DataFrame:
    df = shared_features(df)
    return df.assign(
        sin_time=np.sin(2 * np.pi * df['time'] / 24),
        cos_time=np.cos(2 * np.pi * df['time'] / 24),
        sin_direction=np.sin(2 * np.pi * df['direction'] / 360),
        cos_direction=np.cos(2 * np.pi * df['direction'] / 360),
        sin_dayofyear=np.sin(2 * np.pi * df['dayofyear'] / 365),
        cos_dayofyear=np.cos(2 * np.pi * df['dayofyear'] / 365),
        sin_weekday=np.sin(2 * np.pi * df['weekday'] / 6),
        cos_weekday=np.cos(2 * np.pi * df['weekday'] / 6),
        direction_bucket=pd.cut(df['direction'], bins=37, labels=False)
    ).drop(columns=['pickup_datetime', 'time', 'direction', 'weekday', 'dayofyear'])


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 25 and 61 on one part; the pickup time is parsed first if it is still text."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.reset_index(drop=True)
        if not pd.api.types.is_datetime64_any_dtype(X['pickup_datetime']):
            X = _parse_time(X)
        return modelling_features(X)


def _rmse(y: Any, pred: Any) -> float:
    return float(np.sqrt(mean_squared_error(y, pred)))


class FareBlend(RegressorMixin, BaseEstimator):
    """Cells 14 and 62–71: LightGBM and KNN on a fixed validation split, blended by its RMSE."""

    def __init__(self, ranges: tuple[float, ...] | None = None, num_leaves: int = 1200,
                 learning_rate: float = 0.03, random_state: int = 0) -> None:
        self.ranges = ranges
        self.num_leaves = num_leaves
        self.learning_rate = learning_rate
        self.random_state = random_state

    def _adj_dist(self, x: pd.DataFrame) -> pd.DataFrame:
        rates = self.fares_by_direction_
        x = x.copy()
        x['adj_dist'] = [rates[i] for i in x.direction_bucket] * x.distance / rates.max()
        return x.drop(columns=['direction_bucket'])

    def fit(self, X: pd.DataFrame, y: Any) -> "FareBlend":
        train = X.assign(fare_amount=np.asarray(y))
        if self.ranges is not None:
            plo, phi, pla, pha, dlo, dhi, dla, dha = self.ranges
            train = (train
                     .query(f'{plo} <= pickup_longitude <= {phi}')
                     .query(f'{pla} <= pickup_latitude <= {pha}')
                     .query(f'{dlo} <= dropoff_longitude <= {dhi}')
                     .query(f'{dla} <= dropoff_latitude <= {dha}'))
        x = train.drop(columns=['fare_amount'])
        y_all = train['fare_amount'].values
        x_train, x_val, y_train, y_val = train_test_split(x, y_all, test_size=0.1, random_state=0)
        fare_per_km = y_train * 1000 / (x_train.distance + 5)
        self.fares_by_direction_ = (x_train.assign(fare_per_km=fare_per_km)
                                    .query('5 < distance').groupby('direction_bucket')['fare_per_km'].mean())
        x_train, x_val = self._adj_dist(x_train), self._adj_dist(x_val)

        min_rmse = 1000.0
        for n in K_CHOICES:
            knn = KNeighborsRegressor(n_neighbors=n)
            knn.fit(x_train[KNN_COLS], y_train)
            pred = knn.predict(x_val[KNN_COLS])
            rmse = _rmse(y_val, pred)
            if rmse < min_rmse:
                min_rmse, self.knn_, knn_pred = rmse, knn, pred

        params = {**LGBM_PARAMS, 'learning_rate': self.learning_rate, 'num_leaves': self.num_leaves,
                  'seed': self.random_state, 'num_threads': N_JOBS, 'verbose': -1}
        self.lgbm_ = lgbm.train(params=params, train_set=lgbm.Dataset(x_train, y_train),
                                valid_sets=lgbm.Dataset(x_val, y_val))
        lgbm_pred = self.lgbm_.predict(x_val, num_iteration=self.lgbm_.best_iteration)

        d = {}
        for a in np.linspace(0, 1, 101):
            d[a] = _rmse(y_val, lgbm_pred * (1 - a) + knn_pred * a)
        self.alpha_ = min(d, key=d.get)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        x = self._adj_dist(X)
        lgbm_pred = self.lgbm_.predict(x, num_iteration=self.lgbm_.best_iteration)
        knn_pred = self.knn_.predict(x[KNN_COLS])
        return np.asarray(lgbm_pred * (1 - self.alpha_) + knn_pred * self.alpha_)


def holdout_ranges(x_held: pd.DataFrame) -> tuple[float, ...]:
    """Cell 62: the training rows are kept within the test coordinates ± 0.1."""
    out: list[float] = []
    for column in ['pickup_longitude', 'pickup_latitude', 'dropoff_longitude', 'dropoff_latitude']:
        out += [x_held[column].min() - 0.1, x_held[column].max() + 0.1]
    return tuple(out)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", FareBlend())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    train = clean_df(frame.loc[~test, [TARGET, *FEATURES]].reset_index(drop=True))
    # 02.11 (e): a holdout row without dropoff coordinates breaks the author's bearing
    # lookup (KeyError: nan); the original gets the same fill (patches.md).
    held = frame.loc[test, FEATURES].reset_index(drop=True).fillna(0)
    if "features" in pipeline.named_steps:
        pipeline.set_params(model__ranges=holdout_ranges(pipeline[:-1].fit_transform(held)))
    pipeline.fit(train.drop(columns=[TARGET]), train[TARGET].to_numpy())
    predicted = pipeline.predict(held)
    metric = _rmse(frame.loc[test, TARGET].to_numpy(), predicted)
    return RunResult(metric, frame.index[test].to_numpy(), predicted)
