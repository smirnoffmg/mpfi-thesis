"""CES adapter: Kaggle kernel btyuhas/bayesian-optimization-with-xgboost (E70, transfer of 06.11.2026).

new-york-city-taxi-fare-prediction: the fare of a taxi ride, scored by RMSE. The
notebook's model re-expressed as a scikit-learn Pipeline; the notebook is not executed.
Cell numbers are those of bayesian-optimization-with-xgboost.ipynb.

  features — cell 5: pickup_datetime cut to 16 characters and parsed with the strict
             format '%Y-%m-%d %H:%M' (utc); cells 9, 11: hour, day, month, year,
             Manhattan distances of pickup and dropoff to the city centre and the three
             airports (coordinates typed by the author), longitude and latitude
             differences and the trip's Manhattan distance; pickup_datetime dropped.
             The key column is not a feature (cell 3 reads columns 1–7, cell 26 makes
             it the index of the test).
  model    — cell 7: training rows with any missing value dropped, then rows outside the
             author's box (longitudes −75…−73, latitudes 40…42, passengers 0…8, fare
             0…250) dropped; done on the transformed rows, which is the same filter (a
             derived column is missing only where its inputs are). Cell 15: a quarter of
             the kept rows held out (train_test_split, unseeded by the author: the run's
             seed, 01.11 a); cells 17–18: Bayesian optimisation (bayes_opt, 3 random and
             5 guided points, expected improvement) of max_depth 3–7, gamma 0–1 and
             colsample_bytree 0.3–0.9, each point scored by xgb.cv (3 folds, 100 rounds,
             eta 0.1, subsample 0.8, rmse) on the other three quarters; cells 20, 22: the
             best point's three settings alone (max_depth as int, every other setting the
             xgboost default) trained for 250 rounds on those three quarters. Cell 26:
             prediction of the holdout, which is neither cleaned nor filtered.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
bayes_opt 3 takes the acquisition function in the constructor (`acq='ei'` of cell 18 →
ExpectedImprovement(xi=0.0), the old maximize default xi, unverified) and reports the best
point as `.max['params']` (cell 20's `res['max']['max_params']`). xgboost's seed (library
default 0) and xgb.cv's fold seed (default 0) are replaced by the run's seed; boosters run
on CES_N_JOBS threads.

Not carried over: the validation and training RMSE printed in cell 22 (the validation
score is kept as `valid_rmse_`), the feature-importance plot (cell 24), the submission
file (cell 28). nrows=2_000_000 of cell 3 is above our row count (05.11 v).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), RMSE,
predictions are the fares.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from bayes_opt import BayesianOptimization, acquisition
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "btyuhas/bayesian-optimization-with-xgboost"
COMPETITION = "new-york-city-taxi-fare-prediction"
TASK = "regression"
TARGET = "fare_amount"
METRIC = "rmse"
MSS_COLUMNS = ("pickup_datetime", "dropoff_longitude", "dropoff_latitude")  # 20.10/4
# The final booster's rounds; its other settings are chosen by the search inside fit.
MODEL_PARAMS = ("n_rounds",)
SPLIT_SEED = kaggle.SPLIT_SEED
KEY = "key"

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

NYC = (-74.0063889, 40.7141667)
JFK = (-73.7822222222, 40.6441666667)
EWR = (-74.175, 40.69)
LGR = (-73.87, 40.77)
BOUNDS = {'max_depth': (3, 7), 'gamma': (0, 1), 'colsample_bytree': (0.3, 0.9)}


def _dist(pickup_lat: Any, pickup_long: Any, dropoff_lat: Any, dropoff_long: Any) -> Any:
    return np.abs(dropoff_lat - pickup_lat) + np.abs(dropoff_long - pickup_long)


def _transform(data: pd.DataFrame) -> pd.DataFrame:
    data['hour'] = data['pickup_datetime'].dt.hour
    data['day'] = data['pickup_datetime'].dt.day
    data['month'] = data['pickup_datetime'].dt.month
    data['year'] = data['pickup_datetime'].dt.year
    data = data.drop('pickup_datetime', axis=1)
    data['distance_to_center'] = _dist(NYC[1], NYC[0], data['pickup_latitude'], data['pickup_longitude'])
    data['pickup_distance_to_jfk'] = _dist(JFK[1], JFK[0], data['pickup_latitude'], data['pickup_longitude'])
    data['dropoff_distance_to_jfk'] = _dist(JFK[1], JFK[0], data['dropoff_latitude'], data['dropoff_longitude'])
    data['pickup_distance_to_ewr'] = _dist(EWR[1], EWR[0], data['pickup_latitude'], data['pickup_longitude'])
    data['dropoff_distance_to_ewr'] = _dist(EWR[1], EWR[0], data['dropoff_latitude'], data['dropoff_longitude'])
    data['pickup_distance_to_lgr'] = _dist(LGR[1], LGR[0], data['pickup_latitude'], data['pickup_longitude'])
    data['dropoff_distance_to_lgr'] = _dist(LGR[1], LGR[0], data['dropoff_latitude'], data['dropoff_longitude'])
    data['long_dist'] = data['pickup_longitude'] - data['dropoff_longitude']
    data['lat_dist'] = data['pickup_latitude'] - data['dropoff_latitude']
    data['dist'] = _dist(data['pickup_latitude'], data['pickup_longitude'],
                         data['dropoff_latitude'], data['dropoff_longitude'])
    return data


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 5, 9 and 11, row by row."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        data = X.drop(columns=[KEY], errors="ignore").copy()
        data['pickup_datetime'] = data['pickup_datetime'].str.slice(0, 16)
        data['pickup_datetime'] = pd.to_datetime(data['pickup_datetime'], utc=True, format='%Y-%m-%d %H:%M')
        return _transform(data)


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(how='any', axis='rows')
    mask = df['pickup_longitude'].between(-75, -73)
    mask &= df['dropoff_longitude'].between(-75, -73)
    mask &= df['pickup_latitude'].between(40, 42)
    mask &= df['dropoff_latitude'].between(40, 42)
    mask &= df['passenger_count'].between(0, 8)
    mask &= df['fare_amount'].between(0, 250)
    return df[mask]


class BayesOptXGB(RegressorMixin, BaseEstimator):
    """Cells 7, 15, 17, 18, 20, 22: clean, hold out a quarter, search, train the best point."""

    def __init__(self, n_rounds: int = 250, random_state: int = 0) -> None:
        self.n_rounds = n_rounds
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "BayesOptXGB":
        seed = self.random_state
        df = _clean(X.assign(fare_amount=np.asarray(y)))
        X_train, X_test, y_train, y_test = train_test_split(
            df.drop('fare_amount', axis=1), df['fare_amount'], test_size=0.25, random_state=seed)
        dtrain = xgb.DMatrix(X_train, label=y_train)

        def xgb_evaluate(max_depth: float, gamma: float, colsample_bytree: float) -> float:
            params = {'eval_metric': 'rmse', 'max_depth': int(max_depth), 'subsample': 0.8,
                      'eta': 0.1, 'gamma': gamma, 'colsample_bytree': colsample_bytree,
                      'nthread': N_JOBS, 'seed': seed}
            cv_result = xgb.cv(params, dtrain, num_boost_round=100, nfold=3, seed=seed)
            return -1.0 * cv_result['test-rmse-mean'].iloc[-1]

        search = BayesianOptimization(xgb_evaluate, dict(BOUNDS), random_state=seed, verbose=0,
                                      acquisition_function=acquisition.ExpectedImprovement(xi=0.0))
        search.maximize(init_points=3, n_iter=5)
        params = dict(search.max['params'])
        params['max_depth'] = int(params['max_depth'])
        self.best_params_ = dict(params)
        params.update(nthread=N_JOBS, seed=seed)
        self.booster_ = xgb.train(params, dtrain, num_boost_round=self.n_rounds)
        self.valid_rmse_ = float(np.sqrt(mean_squared_error(
            y_test, self.booster_.predict(xgb.DMatrix(X_test)))))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.booster_.predict(xgb.DMatrix(X))


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", BayesOptXGB())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    predicted = pipeline.predict(features.loc[test])
    metric = float(np.sqrt(mean_squared_error(frame.loc[test, TARGET], predicted)))
    return RunResult(metric, frame.index[test].to_numpy(), predicted)
