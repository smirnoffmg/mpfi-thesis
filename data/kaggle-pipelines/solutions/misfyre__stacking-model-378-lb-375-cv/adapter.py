"""CES adapter: Kaggle kernel misfyre/stacking-model-378-lb-375-cv (E70, 05.11.2026).

nyc-taxi-trip-duration: the duration of a taxi trip in seconds, scored by RMSLE. The
author's script (its header names Nick Sarris, ngs5st, as author) re-expressed as a
scikit-learn Pipeline; the script is not executed. Line numbers are those of
original/stacking-model-378-lb-375-cv.py.

  features — create_features (lines 93–214), kept as written: date parts of
             pickup_datetime, pickup_dt in seconds since the earliest training pickup
             (the holdout too, line 115), haversine and "dummy Manhattan" distances,
             centre point, bearing, PCA of all pickup and dropoff coordinates of the
             training part and the holdout together (lines 161–173), its Manhattan
             distance, and north-south / east-west flags (lines 181–195; the north-south
             tie test compares pickup_latitude with dropoff_longitude, an author slip,
             kept). Columns dropped as in lines 197–201; no text column is left, so the
             label-encoding loop (lines 207–212) does nothing. Like the author's
             train/test pair it is fitted on every row at once: the training part first,
             the holdout after (`first_part` rows).
  model    — model_1 and model_2 (lines 216–318): out-of-fold stacking over KFold(5,
             shuffle, random_state 2017) of the training part, the target log(y + 1):
             LightGBM (gbdt, 96 leaves, depth 6, feature_fraction 0.9, bagging 0.95 every
             5, lr 0.1, 400 rounds), xgboost (gbtree, lr 0.1, depth 14, subsample 0.8,
             colsample_bytree and _bylevel 0.7, up to 400 rounds, stopping after 10 on the
             fold's validation part) and CatBoost (depth 10, 300 iterations, RMSE, best
             model on the fold's validation part); each test prediction is the mean of the
             five fold models. The second level is xgboost (eta 0.1, subsample 0.9, depth 5,
             min_child_weight 10) on the three out-of-fold columns in the order CatBoost,
             xgboost, LightGBM, its rounds the length of xgb.cv (5 folds, seed 2017,
             stopping after 25 of 500) minus one, as the author counts them; the prediction
             is exp, not exp − 1, of its output (line 317), kept.

Seeds: the author fixes 2017 on every model (lines 17, 33, 51, 268–269, 304) and on the
folds (line 243, and xgb.cv's seed, line 306). The run's model seed replaces the models'
2017; the fold seeds stay 2017.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
sklearn.model_selection.KFold for the removed sklearn.cross_validation one (the same
shuffled folds); LightGBM gets no early_stopping_round, which LightGBM 4 refuses without
a validation set (the author passes none, line 44). Threads: CES_N_JOBS for every
booster (the author asks CatBoost for 16).

Not transferred: the CV prints (lines 275–277, 313–314), the .npy files that pass the
first level to the second (lines 282–284, 289–291; passed in memory here) and the
submission file. dropoff_datetime is parsed by the author (line 96) and dropped from the
features (line 197); it is not in the competition frame (12.10/12).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
RMSLE, predictions in seconds.
"""

import os
from pathlib import Path
from typing import Any

import catboost as ctb
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.metrics import mean_squared_log_error
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "misfyre/stacking-model-378-lb-375-cv"
COMPETITION = "nyc-taxi-trip-duration"
TASK = "regression"
TARGET = "trip_duration"
METRIC = "rmsle"
MSS_COLUMNS = ("pickup_longitude", "dropoff_latitude", "pickup_latitude")  # 20.10/4
# The boosters are built inside the stack's fit, out of mpfi's sight.
MODEL_PARAMS = ("lgb_num_leaves", "xgb_max_depth", "ctb_depth")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
FOLD_SEED = 2017

COLS_TO_DROP = ['id', 'pickup_datetime', 'dropoff_datetime', 'trip_duration', 'check_trip_duration',
                'pickup_date', 'avg_speed_h', 'avg_speed_m', 'pickup_lat_bin', 'pickup_long_bin',
                'center_lat_bin', 'center_long_bin', 'pickup_dt_bin']


def haversine_array(lat1: Any, lng1: Any, lat2: Any, lng2: Any) -> Any:
    lat1, lng1, lat2, lng2 = map(np.radians, (lat1, lng1, lat2, lng2))
    AVG_EARTH_RADIUS = 6371
    lat = lat2 - lat1
    lng = lng2 - lng1
    d = np.sin(lat * 0.5) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(lng * 0.5) ** 2
    return 2 * AVG_EARTH_RADIUS * np.arcsin(np.sqrt(d))


def dummy_manhattan_distance(lat1: Any, lng1: Any, lat2: Any, lng2: Any) -> Any:
    a = haversine_array(lat1, lng1, lat1, lng2)
    b = haversine_array(lat1, lng1, lat2, lng1)
    return a + b


def bearing_array(lat1: Any, lng1: Any, lat2: Any, lng2: Any) -> Any:
    lng_delta_rad = np.radians(lng2 - lng1)
    lat1, lng1, lat2, lng2 = map(np.radians, (lat1, lng1, lat2, lng2))
    y = np.sin(lng_delta_rad) * np.cos(lat2)
    x = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(lng_delta_rad)
    return np.degrees(np.arctan2(y, x))


def _own_features(df: pd.DataFrame, pickup_min: Any) -> None:
    df['pickup_datetime'] = pd.to_datetime(df.pickup_datetime)
    df['store_and_fwd_flag'] = 1 * (df.store_and_fwd_flag.values == 'Y')
    df.loc[:, 'pickup_date'] = df['pickup_datetime'].dt.date
    df.loc[:, 'pickup_weekday'] = df['pickup_datetime'].dt.weekday
    df.loc[:, 'pickup_day'] = df['pickup_datetime'].dt.day
    df.loc[:, 'pickup_month'] = df['pickup_datetime'].dt.month
    df.loc[:, 'pickup_hour'] = df['pickup_datetime'].dt.hour
    df.loc[:, 'pickup_minute'] = df['pickup_datetime'].dt.minute
    minimum = df['pickup_datetime'].min() if pickup_min is None else pickup_min
    df.loc[:, 'pickup_dt'] = (df['pickup_datetime'] - minimum).map(lambda x: x.total_seconds())
    coords = (df['pickup_latitude'].values, df['pickup_longitude'].values,
              df['dropoff_latitude'].values, df['dropoff_longitude'].values)
    df['distance_haversine'] = haversine_array(*coords)
    df['distance_dummy_manhattan'] = dummy_manhattan_distance(*coords)
    df['center_latitude'] = (df['pickup_latitude'].values + df['dropoff_latitude'].values) / 2
    df['center_longitude'] = (df['pickup_longitude'].values + df['dropoff_longitude'].values) / 2
    df['pickup_lat_bin'] = np.round(df['pickup_latitude'], 2)
    df['pickup_long_bin'] = np.round(df['pickup_longitude'], 2)
    df['center_lat_bin'] = np.round(df['center_latitude'], 2)
    df['center_long_bin'] = np.round(df['center_longitude'], 2)
    df['pickup_dt_bin'] = (df['pickup_dt'] // (3 * 3600))
    df.loc[:, 'direction'] = bearing_array(*coords)


def _pca_features(df: pd.DataFrame, pca: PCA) -> None:
    pickup = pca.transform(df[['pickup_latitude', 'pickup_longitude']])
    dropoff = pca.transform(df[['dropoff_latitude', 'dropoff_longitude']])
    df['pickup_pca0'] = pickup[:, 0]
    df['pickup_pca1'] = pickup[:, 1]
    df['dropoff_pca0'] = dropoff[:, 0]
    df['dropoff_pca1'] = dropoff[:, 1]
    df['pca_manhattan'] = np.abs(df['dropoff_pca1'] - df['pickup_pca1']) + \
        np.abs(df['dropoff_pca0'] - df['pickup_pca0'])


def _direction_flags(df: pd.DataFrame) -> None:
    df['direction_ns'] = (df.pickup_latitude > df.dropoff_latitude) * 1 + 1
    indices = df[(df.pickup_latitude == df.dropoff_longitude) & (df.pickup_latitude != 0)].index
    df.loc[indices, 'direction_ns'] = 0
    df['direction_ew'] = (df.pickup_longitude > df.dropoff_longitude) * 1 + 1
    indices = df[(df.pickup_longitude == df.dropoff_longitude) & (df.pickup_longitude != 0)].index
    df.loc[indices, 'direction_ew'] = 0


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Lines 93–214 over every row: the training part first, the holdout after."""

    def __init__(self, first_part: int = 0) -> None:
        self.first_part = first_part

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        cut = self.first_part or len(X)
        train, test = X.iloc[:cut].copy(), X.iloc[cut:].copy()
        _own_features(train, None)
        _own_features(test, train['pickup_datetime'].min())
        full = pd.concat([train, test]).reset_index(drop=True)
        coords = np.vstack((full[['pickup_latitude', 'pickup_longitude']],
                            full[['dropoff_latitude', 'dropoff_longitude']]))
        pca = PCA().fit(coords)
        for part in (train, test):
            _pca_features(part, pca)
            _direction_flags(part)
        features = [f for f in train.columns if f not in COLS_TO_DROP]
        return pd.concat([train[features], test[features]])


def _xgb_fold(params: dict[str, Any], xtra: Any, ytra: Any, xte: Any, yte: Any) -> Any:
    params = dict(params)
    nrounds = params.pop('nrounds', 400)
    dtrain = xgb.DMatrix(xtra, label=ytra)
    dvalid = xgb.DMatrix(xte, label=yte)
    watchlist = [(dtrain, 'train'), (dvalid, 'eval')]
    return xgb.train(params, dtrain, nrounds, watchlist, early_stopping_rounds=10,
                     verbose_eval=False)


def _lgb_fold(params: dict[str, Any], xtra: Any, ytra: Any, xte: Any, yte: Any) -> Any:
    params = dict(params)
    nrounds = params.pop('nrounds', 400)
    dtrain = lgb.Dataset(xtra, label=ytra.ravel())
    # LightGBM 4 refuses early stopping without a validation set; the author's 2017
    # LightGBM ran without one, so all 400 rounds (20.10/7).
    params.pop('early_stopping_round')
    return lgb.train(params, dtrain, nrounds)


def _ctb_fold(seed: int, depth: int, xtra: Any, ytra: Any, xte: Any, yte: Any) -> Any:
    model = ctb.CatBoostRegressor(depth=depth, iterations=300, random_seed=seed,
                                  use_best_model=True, loss_function='RMSE',
                                  thread_count=N_JOBS, eval_metric='RMSE',
                                  verbose=False, allow_writing_files=False)
    model.fit(X=pd.DataFrame(xtra), y=pd.DataFrame(ytra),
              eval_set=(pd.DataFrame(xte), pd.DataFrame(yte)), use_best_model=True)
    return model


class StackedTrips(RegressorMixin, BaseEstimator):
    """model_1 and model_2 (lines 216–318) on log(y + 1); predicts exp of the stack."""

    def __init__(self, lgb_num_leaves: int = 96, xgb_max_depth: int = 14, ctb_depth: int = 10,
                 random_state: int = 2017) -> None:
        self.lgb_num_leaves = lgb_num_leaves
        self.xgb_max_depth = xgb_max_depth
        self.ctb_depth = ctb_depth
        self.random_state = random_state

    def _first_level(self) -> list[tuple[str, Any]]:
        seed = self.random_state
        lgb_params = {'boosting_type': 'gbdt', 'objective': 'regression', 'metric': 'rmse',
                      'num_leaves': self.lgb_num_leaves, 'max_depth': 6, 'feature_fraction': 0.9,
                      'bagging_fraction': 0.95, 'bagging_freq': 5, 'learning_rate': 0.1,
                      'early_stopping_round': 20, 'seed': seed, 'num_threads': N_JOBS}
        xgb_params = {'booster': 'gbtree', 'objective': 'reg:linear', 'learning_rate': 0.1,
                      'max_depth': self.xgb_max_depth, 'subsample': 0.8, 'colsample_bytree': 0.7,
                      'colsample_bylevel': 0.7, 'silent': 1, 'seed': seed, 'nthread': N_JOBS}
        return [
            ('lgb', lambda *a: _lgb_fold(lgb_params, *a)),
            ('xgb', lambda *a: _xgb_fold(xgb_params, *a)),
            ('ctb', lambda *a: _ctb_fold(seed, self.ctb_depth, *a)),
        ]

    def fit(self, X: pd.DataFrame, y: Any) -> "StackedTrips":
        train = np.array(X)
        labels = np.log(np.asarray(y) + 1)
        folds = list(KFold(n_splits=5, shuffle=True, random_state=FOLD_SEED).split(train))
        oof = {}
        self.fold_models_: dict[str, list[Any]] = {}
        for name, train_fold in self._first_level():
            oof[name] = np.zeros((train.shape[0],))
            self.fold_models_[name] = []
            for train_index, test_index in folds:
                model = train_fold(train[train_index], labels[train_index],
                                   train[test_index], labels[test_index])
                oof[name][test_index] = _predict(name, model, train[test_index])
                self.fold_models_[name].append(model)
        stacked = np.column_stack([oof['ctb'], oof['xgb'], oof['lgb']])
        params = {'objective': 'reg:linear', 'eta': 0.1, 'subsample': 0.9, 'silent': 1,
                  'max_depth': 5, 'eval_metric': 'rmse', 'min_child_weight': 10,
                  'seed': self.random_state, 'nthread': N_JOBS}
        dtrain = xgb.DMatrix(stacked, label=labels)
        res = xgb.cv(params, dtrain, num_boost_round=500, nfold=5, seed=FOLD_SEED, stratified=False,
                     early_stopping_rounds=25, verbose_eval=False, show_stdv=True)
        self.best_nrounds_ = res.shape[0] - 1
        self.second_ = xgb.train(params, dtrain, self.best_nrounds_)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        test = np.array(X)
        columns = []
        for name in ('ctb', 'xgb', 'lgb'):
            per_fold = np.empty((5, test.shape[0]))
            for i, model in enumerate(self.fold_models_[name]):
                per_fold[i, :] = _predict(name, model, test)
            columns.append(per_fold.mean(axis=0))
        return np.exp(self.second_.predict(xgb.DMatrix(np.column_stack(columns))))


def _predict(name: str, model: Any, x: np.ndarray) -> np.ndarray:
    if name == 'xgb':
        return model.predict(xgb.DMatrix(x))
    return model.predict(x)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", StackedTrips())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    if "features" in pipeline.named_steps:
        pipeline.set_params(features__first_part=len(train))
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    model.fit(features.iloc[:len(train)], train[TARGET].to_numpy())
    predicted = model.predict(features.iloc[len(train):])
    metric = np.sqrt(mean_squared_log_error(held[TARGET].to_numpy(), np.clip(predicted, 0, None)))
    return RunResult(float(metric), held.index.to_numpy(), predicted)
