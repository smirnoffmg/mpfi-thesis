"""CES adapter: Kaggle kernel judesen/fare-prediction (E70, 04.11.2026).

new-york-city-taxi-fare-prediction: the fare of a taxi ride. The notebook's blend
re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell numbers are
those of fare-prediction.ipynb.

  features — cell 6 over every row given: coordinate differences, straight distances
             and their sines and cosines, the author's "haversine" (square roots of
             sines, NaN where a sine is negative or a > 1, kept as written), bearing,
             and the date parts of pickup_datetime. Only `haversine` reaches the model
             (cell 10); the rest are computed because the row filter of cell 6
             (`dropna`) looks at them. The raw columns pass through for the filters.
  model    — FareBlend:
             fit: training rows filtered as the author does — rows with a gap (cell 1),
             fare in (0, 200), coordinates in (−300, 300), at most 8 passengers
             (cell 4), haversine not 0 and no gap in the cell 6 features (cell 6);
             then on `haversine` alone (cell 10) LinearRegression and
             RandomForestRegressor with the library's defaults (cell 12), and
             xgb.train (objective reg:linear, rmse, 200 rounds, early stopping after 20)
             on 80 % of those rows, stopping on the other 20 % drawn by
             train_test_split(random_state=123) (cell 13).
             predict: `haversine` gaps filled with the median of the rows predicted
             (cell 8: the test is filled with its own median), the blend
             (1·LR + 1·RF + 3·XGB) / 5 (cell 15), rounded to cents as in the
             submission (cell 17).

Not carried over: NaN counts, describe, pairplot and correlation heatmap (cells 1–5,
7, 9), printing of predictions (cells 14, 16, 18), the submission file (cell 17).

Seeds: the forest is unseeded in the notebook and xgb.train runs with seed 0; both take
the run's model seed (01.11 a). The author's split for early stopping keeps its fixed
random_state 123. LinearRegression has no seed.

Today's libraries (20.10/7): RandomForestRegressor() has 100 trees in scikit-learn 1.9
(10 before 0.22; the author's Kaggle image of 2018 is presumed to have had 10,
unverified); xgboost 3.4.1 trains hist trees and predicts the best iteration through
iteration_range (ntree_limit was removed); reg:linear is still accepted (deprecated alias
of reg:squarederror). The week columns of cell 6 use isocalendar
(dt.week was removed from pandas); they never reach the model.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
RMSE (the competition's), predictions are fares.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "judesen/fare-prediction"
COMPETITION = "new-york-city-taxi-fare-prediction"
TASK = "regression"
TARGET = "fare_amount"
METRIC = "rmse"
MSS_COLUMNS = ("pickup_datetime", "dropoff_longitude", "dropoff_latitude")  # 20.10/4
# The three models are built in fit, out of reach of mpfi's own choice.
MODEL_PARAMS = ("rf_trees", "xgb_rounds")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
COORDS = ["pickup_longitude", "pickup_latitude", "dropoff_longitude", "dropoff_latitude"]


def _cell6(dataset: pd.DataFrame) -> pd.DataFrame:
    dataset = dataset.copy()
    dataset['longitude_distance'] = dataset['pickup_longitude'] - dataset['dropoff_longitude']
    dataset['latitude_distance'] = dataset['pickup_latitude'] - dataset['dropoff_latitude']
    dataset['distance_travelled'] = (dataset['longitude_distance'] ** 2 + dataset['latitude_distance'] ** 2) ** .5
    product = (dataset['longitude_distance'] ** 2 * dataset['latitude_distance'] ** 2) ** .5
    dataset['distance_travelled_sin'] = np.sin(product)
    dataset['distance_travelled_cos'] = np.cos(product)
    dataset['distance_travelled_sin_sqrd'] = np.sin(product) ** 2
    dataset['distance_travelled_cos_sqrd'] = np.cos(product) ** 2
    R = 6371e3
    phi1 = np.radians(dataset['pickup_latitude'])
    phi2 = np.radians(dataset['dropoff_latitude'])
    phi_chg = np.radians(dataset['pickup_latitude'] - dataset['dropoff_latitude'])
    delta_chg = np.radians(dataset['pickup_longitude'] - dataset['dropoff_longitude'])
    with np.errstate(invalid="ignore"):
        a = np.sin(phi_chg / 2) ** .5 + np.cos(phi1) * np.cos(phi2) * np.sin(delta_chg / 2) ** .5
        c = 2 * np.arctan2(a ** .5, (1 - a) ** .5)
    dataset['haversine'] = R * c
    y = np.sin(delta_chg * np.cos(phi2))
    x = np.cos(phi1) * np.sin(phi2) - np.sin(phi1) * np.cos(phi2) * np.cos(delta_chg)
    dataset['bearing'] = np.arctan2(y, x)
    dataset['pickup_datetime'] = pd.to_datetime(dataset['pickup_datetime'])
    dataset['hour_of_day'] = dataset.pickup_datetime.dt.hour
    dataset['day'] = dataset.pickup_datetime.dt.day
    dataset['week'] = dataset.pickup_datetime.dt.isocalendar().week
    dataset['month'] = dataset.pickup_datetime.dt.month
    dataset['day_of_year'] = dataset.pickup_datetime.dt.dayofyear
    dataset['week_of_year'] = dataset.pickup_datetime.dt.isocalendar().week
    return dataset


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cell 6 over every row given; raw columns kept for the training filters."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return _cell6(X)


def _kept_rows(X: pd.DataFrame, y: pd.Series) -> np.ndarray:
    """Cells 1, 4 and 6: the training rows the author keeps (dropna covers every column)."""
    keep = X.notna().all(axis=1).to_numpy() & y.notna().to_numpy()
    keep &= ((y > 0) & (y < 200)).to_numpy()
    for column in COORDS:
        keep &= ((X[column] > -300) & (X[column] < 300)).to_numpy()
    keep &= (X['passenger_count'] <= 8).to_numpy()
    keep &= (X['haversine'] != 0).to_numpy()
    return keep


class FareBlend(RegressorMixin, BaseEstimator):
    """Cells 1, 4, 6 (training filters), 8, 10, 12, 13 and 15."""

    def __init__(self, rf_trees: int = 100, xgb_rounds: int = 200, valid_seed: int = 123,
                 random_state: int = 0) -> None:
        self.rf_trees = rf_trees
        self.xgb_rounds = xgb_rounds
        self.valid_seed = valid_seed
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "FareBlend":
        y = pd.Series(np.asarray(y, dtype=float), index=X.index)
        keep = _kept_rows(X, y)
        x_train, y_train = X.loc[keep, ['haversine']], y[keep]
        self.regr_ = LinearRegression().fit(x_train, y_train)
        self.rfr_ = RandomForestRegressor(n_estimators=self.rf_trees, random_state=self.random_state,
                                          n_jobs=N_JOBS).fit(x_train, y_train)
        x_fit, x_stop, y_fit, y_stop = train_test_split(x_train, y_train, random_state=self.valid_seed,
                                                        test_size=0.2)
        matrix_train = xgb.DMatrix(x_fit, label=y_fit)
        matrix_test = xgb.DMatrix(x_stop, label=y_stop)
        self.xgb_ = xgb.train(params={'objective': 'reg:linear', 'eval_metric': 'rmse',
                                      'seed': self.random_state, 'nthread': N_JOBS},
                              dtrain=matrix_train, num_boost_round=self.xgb_rounds,
                              early_stopping_rounds=20, evals=[(matrix_test, 'test')], verbose_eval=False)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        x_pred = X[['haversine']].copy()
        x_pred['haversine'] = x_pred['haversine'].fillna(x_pred['haversine'].median())
        regr_pred = self.regr_.predict(x_pred)
        rfr_pred = self.rfr_.predict(x_pred)
        xgb_pred = self.xgb_.predict(xgb.DMatrix(x_pred),
                                     iteration_range=(0, self.xgb_.best_iteration + 1))
        prediction = (regr_pred * 1 + rfr_pred * 1 + xgb_pred * 3) / (1 + 1 + 3)
        return np.round(prediction, 2)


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
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    pipeline.fit(train.drop(columns=[TARGET]), train[TARGET])
    predicted = pipeline.predict(held.drop(columns=[TARGET]))
    metric = float(np.sqrt(mean_squared_error(held[TARGET], predicted)))
    return RunResult(metric, held.index.to_numpy(), predicted)
