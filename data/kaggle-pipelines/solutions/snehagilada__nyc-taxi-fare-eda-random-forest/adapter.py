"""CES adapter: Kaggle kernel snehagilada/nyc-taxi-fare-eda-random-forest (E70, 03.11.2026).

new-york-city-taxi-fare-prediction: the fare of a taxi ride. The notebook's tuned random
forest (rf2_model, the last submission and the saved model) re-expressed as an imblearn
Pipeline; the notebook is not executed. Cell numbers are those of
nyc-taxi-fare-eda-random-forest.ipynb.

  read     — the author's dtypes (cell 13): fare_amount, pickup_longitude,
             pickup_latitude and dropoff_longitude as float32 (dropoff_latitude stays
             float64, as the author leaves it); pickup_datetime parsed as a date
             (parse_dates). Holdout rows alike, as the author reads test.csv (cell 14).
  features — row by row, on training and holdout rows alike: haversine distance in km
             (cells 46–48); year, day_of_week (weekday names) and hour of the pickup
             (cells 62, 65); office_hours, 1 for 8–18 h on weekdays (cells 83–84);
             month and day are made and dropped (cells 62, 66, 86), so they are not.
  rows     — training rows only (cells 12–13, 22, 35, 52): a 1 % sample of the rows,
             each row kept when random.random() <= 0.01, drawn in file order from
             Python's global generator, which the author does not seed (seeded by
             01.11 (a): the model seed here, 42 in the author's run of the original);
             then dropna; pickup and dropoff longitude in [−75, −72], latitude in
             [40, 42], fare in [1, 500], passenger_count in [1, 6]; distance ≤ 100.
  encode   — fitted on those rows, before the author's split (cells 89, 93, 98–99,
             115, 133–140): KMeans(15, random_state 42, n_init 10) on the pickup and
             dropoff points stacked as one longitude/latitude table; pick_cluster and
             drop_cluster are its labels of each row's pickup and dropoff;
             MinMaxScaler on the numeric columns (pickup/dropoff coordinates,
             passenger_count, distance, year, hour); OneHotEncoder(handle_unknown
             'ignore') on day_of_week, office_hours, pick_cluster, drop_cluster; the
             model sees the scaled numeric columns, then the one-hot ones (cell 158).
  split    — the author's train_test_split(test_size 0.2, random_state 42) of the
             cleaned rows (cell 111); the forest is fitted on the 80 % (cell 183); the
             20 % only feed printed validation scores.
  model    — RandomForestRegressor(n_estimators 50, max_depth 30, min_samples_leaf 6,
             max_features 0.5, random_state 42) (cells 182–183), whose predictions on
             test.csv are the submission randomforest2_submission.csv (cell 184).

Seeds: the run's model seed goes to the 1 % sample, the KMeans, the split and the
forest; at model seed 42 they are the author's (the sample's 42 is ours, 01.11 (a)).

Where the author's code and a holdout differ from the competition's test.csv: one
holdout row (82195) has no dropoff point, which test.csv never has; KMeans cannot place
a missing point, so the clustering input takes 0 for a missing coordinate (02.11 (e));
the forest still sees the gap in the scaled raw columns (scikit-learn sends it down the
larger child). The same patch is applied to the original (original-env/patches.md).
Today's libraries (20.10/7): OneHotEncoder's sparse=False is sparse_output=False;
pandas 3 refuses to write scaled floats into the int and float32 columns in place
(cell 136), so the scaled block is float64, which older pandas made of it by upcasting.

Not carried over: downloads and listings (cells 7–11), tables, shapes and plots
(cells 16–18, 21, 23, 25–33, 36–37, 39, 41–42, 49, 51, 55–58, 63, 68–80, 89–90, 94,
100–106, 112–113, 116, 119, 137), fare_per_km (cell 54, EDA only), the cluster names
(cell 96), the linear and ridge baselines and their submission (cells 120–125,
142–154; cell 148 prepares the test frame the forest uses, carried over as `encode`),
the untuned forest rf1 (cells 161–164), the hyperparameter curves (cells 171–182,
their values are typed into cell 183) and the joblib dump (cells 188–190).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
RMSE (the competition's), predictions are fares.
"""

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from imblearn import FunctionSampler
from imblearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, OneHotEncoder

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "snehagilada/nyc-taxi-fare-eda-random-forest"
COMPETITION = "new-york-city-taxi-fare-prediction"
TASK = "regression"
TARGET = "fare_amount"
METRIC = "rmse"
MSS_COLUMNS = ("pickup_datetime", "dropoff_longitude", "dropoff_latitude")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
RAW = ['key', 'pickup_datetime', 'pickup_longitude', 'pickup_latitude', 'dropoff_longitude',
       'dropoff_latitude', 'passenger_count']
FLOAT32 = ['pickup_longitude', 'pickup_latitude', 'dropoff_longitude']
NUMERIC = ['pickup_longitude', 'pickup_latitude', 'dropoff_longitude', 'dropoff_latitude',
           'passenger_count', 'distance', 'year', 'hour']
CATEGORICAL = ['day_of_week', 'office_hours', 'pick_cluster', 'drop_cluster']
DAYOFWEEK = {0: 'Monday', 1: 'Tuesday', 2: 'Wednesday', 3: 'Thursday', 4: 'Friday',
             5: 'Saturday', 6: 'Sunday'}


def author_read(X: pd.DataFrame) -> pd.DataFrame:
    """Cells 13–14: the dtypes and the parsed date of read_csv."""
    df = X.astype({c: 'float32' for c in FLOAT32})
    df['pickup_datetime'] = pd.to_datetime(df['pickup_datetime'])
    return df


def haversine(lon1: Any, lat1: Any, lon2: Any, lat2: Any) -> Any:
    """Cell 46."""
    r = 6371
    lon1, lat1, lon2, lat2 = map(np.radians, [lon1, lat1, lon2, lat2])
    delta_lon = lon2 - lon1
    delta_lat = lat2 - lat1
    a = np.sin(delta_lat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(delta_lon / 2) ** 2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    return r * c


def add_features(X: pd.DataFrame) -> pd.DataFrame:
    """Cells 47–48, 62, 65, 83–84, 86."""
    x = X.copy()
    x['distance'] = haversine(x['pickup_longitude'], x['pickup_latitude'],
                              x['dropoff_longitude'], x['dropoff_latitude'])
    x['year'] = x['pickup_datetime'].dt.year
    x['day_of_week'] = x['pickup_datetime'].dt.dayofweek
    x['hour'] = x['pickup_datetime'].dt.hour
    x['day_of_week'] = x['day_of_week'].replace(DAYOFWEEK)
    x['office_hours'] = np.where((x['hour'] >= 8) & (x['hour'] <= 18)
                                 & (~x['day_of_week'].isin(['Saturday', 'Sunday'])), 1, 0)
    return x


def author_rows(X: pd.DataFrame, y: pd.Series, frac: float, seed: int | None) -> tuple[pd.DataFrame, pd.Series]:
    """Cells 12–13 (skiprows draws one number per data row, in order), 22, 35, 52."""
    draw = random.Random(seed)
    sampled = np.array([draw.random() <= frac for _ in range(len(X))])
    X, y = X.loc[sampled], y.loc[sampled].astype('float32')
    complete = X[RAW].notna().all(axis=1) & y.notna()
    X, y = X.loc[complete], y.loc[complete]
    kept = ((X['pickup_longitude'] >= -75) & (X['pickup_longitude'] <= -72)
            & (X['dropoff_longitude'] >= -75) & (X['dropoff_longitude'] <= -72)
            & (X['pickup_latitude'] >= 40) & (X['pickup_latitude'] <= 42)
            & (X['dropoff_latitude'] >= 40) & (X['dropoff_latitude'] <= 42)
            & (y >= 1) & (y <= 500)
            & (X['passenger_count'] >= 1) & (X['passenger_count'] <= 6))
    X, y = X.loc[kept], y.loc[kept]
    near = X['distance'] <= 100
    return X.loc[near], y.loc[near]


class AuthorRows(FunctionSampler):
    """Training rows the author keeps; the 1 % draw takes the model seed."""

    def __init__(self, frac: float = 0.01, random_state: int | None = None) -> None:
        super().__init__(func=None, validate=False)
        self.frac = frac
        self.random_state = random_state

    def fit_resample(self, X: pd.DataFrame, y: pd.Series, **params: Any) -> tuple[pd.DataFrame, pd.Series]:
        return author_rows(X, y, self.frac, self.random_state)


class AuthorSplit(FunctionSampler):
    """Cell 111: the forest sees the author's 80 %."""

    def __init__(self, test_size: float = 0.2, random_state: int | None = 42) -> None:
        super().__init__(func=None, validate=False)
        self.test_size = test_size
        self.random_state = random_state

    def fit_resample(self, X: pd.DataFrame, y: pd.Series, **params: Any) -> tuple[pd.DataFrame, pd.Series]:
        X_train, _, y_train, _ = train_test_split(X, y, test_size=self.test_size,
                                                  random_state=self.random_state)
        return X_train, y_train


class AuthorEncoding(BaseEstimator, TransformerMixin):
    """Cells 89, 93, 98–99, 115, 133–140, 148, 158."""

    def __init__(self, n_clusters: int = 15, random_state: int | None = 42) -> None:
        self.n_clusters = n_clusters
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorEncoding":
        lon_list = list(X['pickup_longitude']) + list(X['dropoff_longitude'])
        lat_list = list(X['pickup_latitude']) + list(X['dropoff_latitude'])
        lon_lat_df = pd.DataFrame({'longitude': lon_list, 'latitude': lat_list})
        self.clusters_ = KMeans(n_clusters=self.n_clusters, random_state=self.random_state,
                                n_init=10).fit(lon_lat_df)
        x = self._add_clusters(X)
        self.scaler_ = MinMaxScaler().fit(x[NUMERIC])
        self.encoder_ = OneHotEncoder(sparse_output=False, handle_unknown='ignore').fit(x[CATEGORICAL])
        self.encoded_ = list(self.encoder_.get_feature_names_out(CATEGORICAL))
        return self

    def _add_clusters(self, X: pd.DataFrame) -> pd.DataFrame:
        x = X.copy()
        x2 = x[['pickup_longitude', 'pickup_latitude']].rename(
            columns={'pickup_longitude': 'longitude', 'pickup_latitude': 'latitude'}).astype(float).fillna(0)
        x3 = x[['dropoff_longitude', 'dropoff_latitude']].rename(
            columns={'dropoff_longitude': 'longitude', 'dropoff_latitude': 'latitude'}).astype(float).fillna(0)
        x['pick_cluster'] = self.clusters_.predict(x2)
        x['drop_cluster'] = self.clusters_.predict(x3)
        return x

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        x = self._add_clusters(X)
        x[CATEGORICAL] = x[CATEGORICAL].astype('category')
        out = pd.DataFrame(self.scaler_.transform(x[NUMERIC]), columns=NUMERIC, index=x.index)
        out[self.encoded_] = self.encoder_.transform(x[CATEGORICAL])
        return out


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    forest = RandomForestRegressor(random_state=42, n_jobs=N_JOBS, n_estimators=50, max_depth=30,
                                   min_samples_leaf=6, max_features=0.5)
    return Pipeline([
        ("read", FunctionTransformer(author_read)),
        ("features", FunctionTransformer(add_features)),
        ("rows", AuthorRows()),
        ("encode", AuthorEncoding()),
        ("split", AuthorSplit()),
        ("model", forest),
    ])


def rmse(y: Any, y0: Any) -> float:
    return float(np.sqrt(np.mean((np.asarray(y0, dtype=float) - np.asarray(y, dtype=float)) ** 2)))


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    predicted = pipeline.predict(features.loc[test])
    return RunResult(rmse(frame.loc[test, TARGET], predicted), frame.index[test].to_numpy(), predicted)
