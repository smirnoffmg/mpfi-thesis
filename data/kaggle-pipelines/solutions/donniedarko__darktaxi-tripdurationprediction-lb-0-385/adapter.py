"""CES adapter: Kaggle kernel donniedarko/darktaxi-tripdurationprediction-lb-0-385 (E70, 01.11.2026).

nyc-taxi-trip-duration: the duration of a taxi trip in seconds, scored by RMSLE. The
notebook's XGBoost model re-expressed as a scikit-learn Pipeline; the notebook is not
executed. Cell numbers are those of darktaxi-tripdurationprediction-lb-0-385.ipynb.

  features — the author's feature code, kept as written (cells 3, 8–9, 11, 13–24, 28,
             30–31, 34), over the training part and the holdout together, as the author
             runs it over train and test concatenated (cell 2): the training part first,
             the holdout after. pickup_datetime parsed (cell 3); PCA fitted on the pickup
             and dropoff points within one standard deviation of their mean (cells 8–9)
             and the four rotated coordinates (cell 11); Manhattan distance in the rotated
             plane (cell 13); haversine with the author's cos of degrees, not radians
             (cells 14–15, kept); bearing (cells 16–17); seconds since the first pickup,
             month, ISO week, weekday, hour, fractional weekday and their squared sines
             (cells 19–22); pickups in the trailing 60 minutes (cell 24); MiniBatchKMeans
             with 64 clusters on the same points (cell 28), dropoff cluster (cell 30) and
             the 4-hour rolling mean of hourly trips to that cluster, centred by a shift of
             −120 min (cell 31); the 23 columns of cell 34 in their order.
  model    — two XGBRegressor (1000 trees, max_depth 12, min_child_weight 150, subsample
             0.7, colsample_bytree 0.3, other settings default; cell 39), one per fold of
             KFold(2, shuffle, random_state 1989) on the training part, each stopping
             after 10 rounds without gain on the other fold; prediction is exp of the mean
             of the two log predictions (cells 4, 37, 39, 41).

The author's notebook reads train.csv twice in cell 2, so it has no test rows and writes
an empty submission; the LB score in its title can only come from reading test.csv there.
Here the second table is the holdout, as in the E71 run of the original
(original-env/patches.md).

Seeds: the author seeds only the KFold (1989). MiniBatchKMeans (cell 28) has no seed and
draws from numpy's global generator, so the original is not repeatable; here it takes
the model seed. Model seed s gives KFold 1989 + s, MiniBatchKMeans s and XGBoost s;
s = 0 is the author's KFold and xgboost's default seed.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
`dt.weekofyear` is `dt.isocalendar().week`; `pd.TimeGrouper` is `pd.Grouper(freq=...)`;
`groupby('dropoff_cluster').rolling(...)` no longer returns the grouping column, so the
author's `.drop('dropoff_cluster', axis=1)` after it is gone (the old column was the
mean of a constant, dropped at once); xgboost takes early stopping on the estimator and predicts at the best iteration, as
`ntree_limit=best_ntree_limit` did. Settings the author left unset take today's
xgboost defaults in both; drift is not a transfer error (20.10/7).

Not carried over: plots (cells 10, 29), the correlation heatmap (cell 33), training
logs, the submission file (cells 41–42). dropoff_datetime (cell 3) is not in the frame:
the competition's test has no such column (12.10/12), and no feature uses it.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), RMSLE and
predicted durations on it.

Data: the competition's training frame as check-data built it (E65, 100 000 rows), cached
as <data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.metrics import mean_squared_log_error
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "donniedarko/darktaxi-tripdurationprediction-lb-0-385"
COMPETITION = "nyc-taxi-trip-duration"
TASK = "regression"
TARGET = "trip_duration"
METRIC = "rmsle"
MSS_COLUMNS = ("pickup_longitude", "dropoff_latitude", "pickup_latitude")  # 20.10/4
# The XGBoost settings live inside the two-fold wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "min_child_weight")
SPLIT_SEED = kaggle.SPLIT_SEED
AUTHOR_FOLD_SEED = 1989

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

FEATURES = [
    'vendor_id', 'passenger_count',
    'pickup_latitude', 'pickup_longitude', 'dropoff_latitude', 'dropoff_longitude',
    'pickup_pca0', 'pickup_pca1', 'dropoff_pca0', 'dropoff_pca1',
    'haversine', 'bearing', 'pca_manhattan',
    'pickup_time_delta', 'month', 'weekofyear', 'weekday', 'hour',
    'week_delta', 'week_delta_sin', 'hour_sin',
    'count_60min', 'dropoff_cluster_count'
]


def arrays_haversine(lats1: Any, lngs1: Any, lats2: Any, lngs2: Any, R: float = 6371) -> Any:
    lats_delta_rads = np.radians(lats2 - lats1)
    lngs_delta_rads = np.radians(lngs2 - lngs1)
    a = np.sin(lats_delta_rads / 2)**2 + np.cos(lats1) * np.cos(lats2) * np.sin(lngs_delta_rads / 2)**2
    c = 2 * np.arcsin(a**0.5)
    return R * c


def arrays_bearing(lats1: Any, lngs1: Any, lats2: Any, lngs2: Any) -> Any:
    lats1_rads = np.radians(lats1)
    lats2_rads = np.radians(lats2)
    lngs_delta_rads = np.radians(lngs2 - lngs1)
    y = np.sin(lngs_delta_rads) * np.cos(lats2_rads)
    x = np.cos(lats1_rads) * np.sin(lats2_rads) - np.sin(lats1_rads) * np.cos(lats2_rads) * np.cos(lngs_delta_rads)
    return np.degrees(np.arctan2(y, x))


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 3–34 over every row it is given, in the order given."""

    def __init__(self, n_clusters: int = 8**2, random_state: int = 0) -> None:
        self.n_clusters = n_clusters
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df_all = X.copy()
        df_all['pickup_datetime'] = df_all['pickup_datetime'].apply(pd.Timestamp)

        X_pts = np.vstack((df_all[['pickup_latitude', 'pickup_longitude']],
                           df_all[['dropoff_latitude', 'dropoff_longitude']]))
        min_lat, min_lng = X_pts.mean(axis=0) - X_pts.std(axis=0)
        max_lat, max_lng = X_pts.mean(axis=0) + X_pts.std(axis=0)
        X_pts = X_pts[(X_pts[:, 0] > min_lat) & (X_pts[:, 0] < max_lat)
                      & (X_pts[:, 1] > min_lng) & (X_pts[:, 1] < max_lng)]
        pca = PCA().fit(X_pts)
        df_all['pickup_pca0'] = pca.transform(df_all[['pickup_latitude', 'pickup_longitude']])[:, 0]
        df_all['pickup_pca1'] = pca.transform(df_all[['pickup_latitude', 'pickup_longitude']])[:, 1]
        df_all['dropoff_pca0'] = pca.transform(df_all[['dropoff_latitude', 'dropoff_longitude']])[:, 0]
        df_all['dropoff_pca1'] = pca.transform(df_all[['dropoff_latitude', 'dropoff_longitude']])[:, 1]

        df_all['pca_manhattan'] = \
            (df_all['dropoff_pca0'] - df_all['pickup_pca0']).abs() + \
            (df_all['dropoff_pca1'] - df_all['pickup_pca1']).abs()
        df_all['haversine'] = arrays_haversine(
            df_all['pickup_latitude'], df_all['pickup_longitude'],
            df_all['dropoff_latitude'], df_all['dropoff_longitude'])
        df_all['bearing'] = arrays_bearing(
            df_all['pickup_latitude'], df_all['pickup_longitude'],
            df_all['dropoff_latitude'], df_all['dropoff_longitude'])

        df_all['pickup_time_delta'] = (df_all['pickup_datetime'] -
                                       df_all['pickup_datetime'].min()).dt.total_seconds()
        df_all['month'] = df_all['pickup_datetime'].dt.month
        df_all['weekofyear'] = df_all['pickup_datetime'].dt.isocalendar().week
        df_all['weekday'] = df_all['pickup_datetime'].dt.weekday
        df_all['hour'] = df_all['pickup_datetime'].dt.hour
        df_all['week_delta'] = \
            df_all['pickup_datetime'].dt.weekday + \
            ((df_all['pickup_datetime'].dt.hour + (df_all['pickup_datetime'].dt.minute / 60.0)) / 24.0)
        df_all['week_delta_sin'] = np.sin((df_all['week_delta'] / 7) * np.pi)**2
        df_all['hour_sin'] = np.sin((df_all['hour'] / 24) * np.pi)**2

        df_counts = df_all.set_index('pickup_datetime')[['id']].sort_index()
        df_counts['count_60min'] = df_counts.isnull().rolling('60min').count()['id']
        df_all = df_all.merge(df_counts, on='id', how='left')

        kmeans = MiniBatchKMeans(n_clusters=self.n_clusters, batch_size=32**3,
                                 random_state=self.random_state).fit(X_pts)
        df_all['pickup_cluster'] = kmeans.predict(df_all[['pickup_latitude', 'pickup_longitude']])
        df_all['dropoff_cluster'] = kmeans.predict(df_all[['dropoff_latitude', 'dropoff_longitude']])

        group_freq = '60min'
        df_dropoff_counts = df_all \
            .set_index('pickup_datetime') \
            .groupby([pd.Grouper(freq=group_freq), 'dropoff_cluster']) \
            .agg({'id': 'count'}) \
            .reset_index().set_index('pickup_datetime') \
            .groupby('dropoff_cluster').rolling('240min').mean() \
            .reset_index().set_index('pickup_datetime').shift(freq='-120min').reset_index() \
            .rename(columns={'pickup_datetime': 'pickup_datetime_group', 'id': 'dropoff_cluster_count'})
        df_all['pickup_datetime_group'] = df_all['pickup_datetime'].dt.round(group_freq)
        df_all['dropoff_cluster_count'] = \
            df_all[['pickup_datetime_group', 'dropoff_cluster']].merge(
                df_dropoff_counts, on=['pickup_datetime_group', 'dropoff_cluster'],
                how='left')['dropoff_cluster_count'].fillna(0)
        return df_all[FEATURES]


class TwoFoldXGB(RegressorMixin, BaseEstimator):
    """Cell 39: an XGBoost per fold of a 2-fold split, early stopping on the other fold,
    log target (cell 4), exp of the averaged log predictions (cell 41)."""

    def __init__(self, n_estimators: int = 1000, max_depth: int = 12, min_child_weight: float = 150,
                 subsample: float = 0.7, colsample_bytree: float = 0.3,
                 early_stopping_rounds: int = 10, random_state: int = 0) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.early_stopping_rounds = early_stopping_rounds
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> "TwoFoldXGB":
        X_train = np.asarray(X, dtype=float)
        y_train = np.log(np.asarray(y, dtype=float))
        self.models_ = []
        folds = KFold(n_splits=2, shuffle=True, random_state=AUTHOR_FOLD_SEED + self.random_state)
        for train_ind, val_ind in folds.split(X_train):
            xgb = XGBRegressor(n_estimators=self.n_estimators, max_depth=self.max_depth,
                               min_child_weight=self.min_child_weight, subsample=self.subsample,
                               colsample_bytree=self.colsample_bytree,
                               early_stopping_rounds=self.early_stopping_rounds,
                               random_state=self.random_state, n_jobs=N_JOBS)
            xgb.fit(X_train[train_ind], y_train[train_ind],
                    eval_set=[(X_train[val_ind], y_train[val_ind])], verbose=False)
            self.models_.append(xgb)
        return self

    def predict(self, X: Any) -> np.ndarray:
        X_test = np.asarray(X, dtype=float)
        y_test = np.zeros(len(X_test))
        for xgb in self.models_:
            y_test += xgb.predict(X_test, iteration_range=(0, xgb.best_iteration + 1))
        y_test /= 2
        return np.exp(y_test)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", TwoFoldXGB())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    fit_rows, held_rows = features.iloc[:len(train)], features.iloc[len(train):]
    model.fit(fit_rows, train[TARGET].to_numpy())
    predicted = model.predict(held_rows)
    metric = np.sqrt(mean_squared_log_error(held[TARGET].to_numpy(), predicted))
    return RunResult(float(metric), held.index.to_numpy(), predicted)
