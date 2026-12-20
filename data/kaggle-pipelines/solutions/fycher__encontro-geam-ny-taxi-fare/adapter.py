"""CES adapter: Kaggle kernel fycher/encontro-geam-ny-taxi-fare (E70, 01.11.2026).

new-york-city-taxi-fare-prediction: the fare of a taxi ride. The notebook's linear
regression re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell
numbers are those of encontro-geam-ny-taxi-fare.ipynb.

  features — row by row, on training and holdout rows alike: key dropped (cell 2), the
             absolute latitude and longitude differences of pickup and dropoff
             (abs_lat_diff, abs_lon_diff, cell 37).
  model    — the author's cleaning of the training rows, which needs the fare and so
             sits in the model step: rows with a gap dropped and duplicates dropped
             (cell 2), fares in [2.5, 100] (cell 10), at most 6 passengers (cell 15),
             both points inside latitude [40, 41] and longitude [-74, -73] (cell 19),
             rides with both differences zero dropped (cell 42). Then the fare bins of
             cell 12 (pd.cut at 0, 5, ..., 45 as text, the bin-less fares as "[45+]",
             "(5, 10]" renamed "(05, 10]") stratify the author's 80/20 split
             (train_test_split, test_size 0.2, random_state RSEED, cell 70), and
             LinearRegression is fitted on abs_lat_diff, abs_lon_diff and
             passenger_count of the 80 % (cells 69, 71). The 20 % is the author's
             validation (cells 72–73); here it only decides which rows are fitted on.
             The holdout is predicted on the same three columns; a holdout row with no
             dropoff point (one in the shared holdout) has no difference, which
             LinearRegression.predict refuses, so the gaps of the three model inputs
             are taken as 0 at prediction — the author predicts no test rows, this is
             ours (the same line is in the original's output patch).

The model seed is the split's random_state: the author's RSEED is 42. LinearRegression
itself draws nothing, so a repeat with the same seed gives the same predictions.

The fare bins are written out as the author's pandas wrote them ("(0, 5]", "nan" for a
fare past 45); pandas 3 writes "(0.0, 5.0]" and keeps the gap, and the label order
decides the stratified split. pickup_datetime is not parsed (cell 2 parses it): the
model reads it only in the gap and duplicate checks, where its text says the same.

Not carried over: imports of matplotlib and seaborn, tables, plots and the map images
(cells 3, 5, 7–8, 14, 17–18, 21, 24–33, 38, 40, 43, 46, 48–51, 54–55, 57, 60–62, 66);
the manhattan, euclidean and haversine distances and the pickup date parts (cells 45,
48, 50, 53–54, 58–59) and the color column (cell 31), which the model does not read;
writing data.csv (cell 64); the training/validation report and the mean baseline
(cells 72–74). The author reads the first 1 000 000 rows of train.csv; here the
competition frame of `check-data`. The notebook writes no submission.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
RMSE (the competition's), predictions are fares.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "fycher/encontro-geam-ny-taxi-fare"
COMPETITION = "new-york-city-taxi-fare-prediction"
TASK = "regression"
TARGET = "fare_amount"
METRIC = "rmse"
MSS_COLUMNS = ("pickup_datetime", "dropoff_longitude", "dropoff_latitude")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

FEATURES = ['abs_lat_diff', 'abs_lon_diff', 'passenger_count']
BINS = list(range(0, 50, 5))
BIN_LABELS = [f'({lo}, {hi}]' for lo, hi in zip(BINS[:-1], BINS[1:])]


class AbsoluteDifferences(BaseEstimator, TransformerMixin):
    """Cells 2 and 37: key dropped, absolute latitude and longitude differences."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AbsoluteDifferences":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        data = X.drop(columns=['key'], errors='ignore').copy()
        data['abs_lat_diff'] = (data['dropoff_latitude'] - data['pickup_latitude']).abs()
        data['abs_lon_diff'] = (data['dropoff_longitude'] - data['pickup_longitude']).abs()
        return data


def author_cleaning(data: pd.DataFrame) -> pd.DataFrame:
    """Cells 2, 10, 15, 19 and 42 on the training rows, fare included."""
    data = data.dropna()
    data = data.drop_duplicates()
    data = data[data['fare_amount'].between(left=2.5, right=100)]
    data = data.loc[data['passenger_count'] <= 6]
    data = data.loc[data['pickup_latitude'].between(40, 41)]
    data = data.loc[data['pickup_longitude'].between(-74, -73)]
    data = data.loc[data['dropoff_latitude'].between(40, 41)]
    data = data.loc[data['dropoff_longitude'].between(-74, -73)]
    no_diff = (data['abs_lat_diff'] == 0) & (data['abs_lon_diff'] == 0)
    return data.loc[~no_diff]


def fare_bins(fare: pd.Series) -> pd.Series:
    """Cell 12 as the author's pandas wrote it: interval text, "[45+]" past the last bin."""
    bins = pd.cut(fare, bins=BINS, labels=BIN_LABELS).astype(object)
    bins = bins.where(bins.notna(), '[45+]')
    return bins.where(bins != '(5, 10]', '(05, 10]')


class AuthorLinearRegression(RegressorMixin, BaseEstimator):
    """Cells 2–42 and 69–71: cleaning, the stratified 80 % split, then the regression."""

    def __init__(self, estimator: Any = None, random_state: int = 42) -> None:
        self.estimator = estimator
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "AuthorLinearRegression":
        data = author_cleaning(X.assign(fare_amount=np.asarray(y, dtype=float)))
        X_train, _, y_train, _ = train_test_split(
            data, np.array(data['fare_amount']), stratify=fare_bins(data['fare_amount']),
            random_state=self.random_state, test_size=0.2)
        base = self.estimator if self.estimator is not None else LinearRegression()
        self.estimator_ = clone(base).fit(X_train[FEATURES], y_train)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.estimator_.predict(X[FEATURES].fillna(0))


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AbsoluteDifferences()),
                     ("model", AuthorLinearRegression(LinearRegression()))])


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
