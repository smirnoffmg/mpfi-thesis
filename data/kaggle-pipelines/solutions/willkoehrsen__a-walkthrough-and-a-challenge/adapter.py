"""CES adapter: Kaggle kernel willkoehrsen/a-walkthrough-and-a-challenge (E70).

new-york-city-taxi-fare-prediction: the fare of a taxi ride. The notebook's last
submission (cell 184, sub_rf_tuned.csv; 21.10/1) re-expressed as a scikit-learn
Pipeline; the notebook is not executed. Cell numbers are those of the .ipynb.

  filters  — in run, on the training part only, as the author filters train and never
             test: rows with a missing value dropped (cell 3), fares outside 2.5–100
             (cell 11), passenger_count 6 and more (cell 22), pickup and dropoff outside
             latitude 40–42 / longitude −75…−72 (cell 27).
  features — absolute latitude and longitude differences (cells 42, 71), haversine
             distance with R = 6378 (cells 75–76), the date and time attributes of
             extract_dateinfo (cell 135) with time=True and start_ref the earliest
             training pickup after the filters (cells 138–139); the twelve columns of
             cell 179 go to the model.
  model    — cells 155, 177–184: fare bins of 5 dollars as strata (cell 13), a stratified
             split of the training rows (random_state 100) whose validation share is set
             aside; random search (100 draws, 3-fold, negative MAE, random_state = run
             seed) over a RandomForestRegressor (random_state = run seed) on a sample of
             the filtered rows (random_state 100, cell 179); the best estimator refitted on
             the training share of the split (cell 182) predicts the holdout.

Not carried over: EDA and plots; the linear regressions and the earlier forests
(cells 86–169), whose submissions precede the last one; manhattan and euclidean
distances (cells 56–57) and the other date attributes, which the twelve features of
cell 179 do not use; the printed validation scores (cell 182).

Behaviour on today's libraries (20.10/7), the same patches as the E71 original
(original-env/patches.md): fare-bin labels as object strings (pandas 3 would keep NaN
and write "(0.0, 5.0]"), dt.week as isocalendar().week, max_features "auto" as 1.0.
On our smaller part (02.11 e, 05.11 v): the author's 1_000_000 validation rows become the
share 0.2 (1_000_000 of the 5_000_000 rows read in cell 3) and the 100_000-row tuning
sample takes every row. The forest accepts a holdout row without coordinates as NaN.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), RMSE.
"""

import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "willkoehrsen/a-walkthrough-and-a-challenge"
COMPETITION = "new-york-city-taxi-fare-prediction"
TASK = "regression"
TARGET = "fare_amount"
METRIC = "rmse"
MSS_COLUMNS = ("pickup_datetime", "dropoff_longitude", "dropoff_latitude")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
RSEED = 100
R = 6378
TIME_FEATURES = ['pickup_frac_day', 'pickup_frac_week', 'pickup_frac_year', 'pickup_Elapsed']
FEATURES = ['abs_lat_diff', 'abs_lon_diff', 'haversine', 'passenger_count',
            'pickup_latitude', 'pickup_longitude',
            'dropoff_latitude', 'dropoff_longitude'] + TIME_FEATURES
# 02.11 (e): the author sets 1_000_000 of the 5_000_000 rows read in cell 3 aside; our part
# has fewer rows than that, so the same share is set aside.
VALID_SIZE = 0.2
TUNE_ROWS = 100_000


def param_grid() -> dict[str, list[Any]]:
    return {
        'n_estimators': list(np.linspace(10, 100).astype(int)),
        'max_depth': [None] + list(np.linspace(5, 30).astype(int)),
        'max_features': [1.0, 'sqrt', None] + list(np.arange(0.5, 1, 0.1)),
        'max_leaf_nodes': [None] + list(np.linspace(10, 50, 500).astype(int)),
        'min_samples_split': [2, 5, 10],
        'bootstrap': [True, False],
    }


def train_filter(train: pd.DataFrame) -> pd.DataFrame:
    """Cells 3, 11, 22, 27."""
    data = train.dropna()
    data = data[data[TARGET].between(left=2.5, right=100)]
    data = data.loc[data['passenger_count'] < 6]
    data = data.loc[data['pickup_latitude'].between(40, 42)]
    data = data.loc[data['pickup_longitude'].between(-75, -72)]
    data = data.loc[data['dropoff_latitude'].between(40, 42)]
    data = data.loc[data['dropoff_longitude'].between(-75, -72)]
    return data


def haversine_np(lon1: Any, lat1: Any, lon2: Any, lat2: Any) -> Any:
    lon1, lat1, lon2, lat2 = map(np.radians, [lon1, lat1, lon2, lat2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    c = 2 * np.arcsin(np.sqrt(a))
    return R * c


def extract_dateinfo(df: pd.DataFrame, date_col: str, start_ref: Any) -> pd.DataFrame:
    """Cell 135 with drop=False, time=True, extra_attr=False."""
    df = df.copy()
    fld = df[date_col]
    pre = re.sub('[Dd]ate', '', date_col)
    pre = re.sub('[Tt]ime', '', pre)
    attr = ['Year', 'Month', 'Week', 'Day', 'Dayofweek', 'Dayofyear', 'Days_in_month',
            'is_leap_year', 'Hour', 'Minute', 'Second']
    for n in attr:
        df[pre + n] = fld.dt.isocalendar().week if n == 'Week' else getattr(fld.dt, n.lower())
    df[pre + 'Days_in_year'] = df[pre + 'is_leap_year'] + 365
    df[pre + 'frac_day'] = ((df[pre + 'Hour']) + (df[pre + 'Minute'] / 60) + (df[pre + 'Second'] / 60 / 60)) / 24
    df[pre + 'frac_week'] = (df[pre + 'Dayofweek'] + df[pre + 'frac_day']) / 7
    df[pre + 'frac_month'] = (df[pre + 'Day'] + (df[pre + 'frac_day'])) / (df[pre + 'Days_in_month'] + 1)
    df[pre + 'frac_year'] = (df[pre + 'Dayofyear'] + df[pre + 'frac_day']) / (df[pre + 'Days_in_year'] + 1)
    df[pre + 'Elapsed'] = (fld - start_ref).dt.total_seconds()
    return df


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 42, 71, 76, 138–139; start_ref is the earliest training pickup."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        self.start_ref_ = pd.to_datetime(X['pickup_datetime']).min()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        df['pickup_datetime'] = pd.to_datetime(df['pickup_datetime'])
        df['abs_lat_diff'] = (df['dropoff_latitude'] - df['pickup_latitude']).abs()
        df['abs_lon_diff'] = (df['dropoff_longitude'] - df['pickup_longitude']).abs()
        df['haversine'] = haversine_np(df['pickup_longitude'], df['pickup_latitude'],
                                       df['dropoff_longitude'], df['dropoff_latitude'])
        df = extract_dateinfo(df, 'pickup_datetime', self.start_ref_)
        return df[FEATURES]


class TunedForest(RegressorMixin, BaseEstimator):
    """Cells 13, 155, 177–182: random search on a sample, refit on the split's training share."""

    def __init__(self, n_iter: int = 100, random_state: int = 0) -> None:
        self.n_iter = n_iter
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "TunedForest":
        y = np.asarray(y)
        # pandas 3 keeps NaN and prints '(0.0, 5.0]' under its string dtype; the labels are
        # the author's only with object strings, and their sort order sets the stratified split.
        with pd.option_context('future.infer_string', False):
            fare_bin = pd.cut(pd.Series(y), bins=list(range(0, 50, 5))).astype(str)
        fare_bin[fare_bin == 'nan'] = '[45+]'
        fare_bin[fare_bin == '(5, 10]'] = '(05, 10]'
        X_train, _, y_train, _ = train_test_split(X, y, stratify=fare_bin.to_numpy(),
                                                  random_state=RSEED, test_size=VALID_SIZE)
        # 02.11 (e), 05.11 (v): the cap is above our row count, so every row is taken, shuffled.
        tune = X.assign(**{TARGET: y}).sample(min(TUNE_ROWS, len(X)), random_state=RSEED)
        search = RandomizedSearchCV(
            RandomForestRegressor(random_state=self.random_state), param_grid(), n_jobs=N_JOBS,
            scoring='neg_mean_absolute_error', cv=3, n_iter=self.n_iter, verbose=1,
            random_state=self.random_state)
        search.fit(tune[FEATURES], np.array(tune[TARGET]))
        self.best_params_ = search.best_params_
        model = search.best_estimator_
        model.n_jobs = N_JOBS
        model.fit(X_train[FEATURES], y_train)
        self.model_ = model
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.array(self.model_.predict(X[FEATURES])).reshape((-1))


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", TunedForest())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    data = train_filter(frame.loc[~test])
    pipeline.fit(data.drop(columns=[TARGET]), data[TARGET])
    held = frame.loc[test]
    predicted = pipeline.predict(held.drop(columns=[TARGET]))
    metric = float(np.sqrt(mean_squared_error(held[TARGET], predicted)))
    return RunResult(metric, held.index.to_numpy(), predicted)
